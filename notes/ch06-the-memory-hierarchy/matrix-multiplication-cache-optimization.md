# High-Performance Matrix Multiplication: From Cache Locality to Blocking

When writing scientific computing or low-level systems code, two algorithms that are mathematically identical — performing the exact same number of arithmetic operations — can differ in real-world execution speed by more than **30x**. 

**Matrix Multiplication** is the classic textbook example used to understand this phenomenon. Although every standard implementation performs $O(N^3)$ arithmetic operations, different implementations interact with the **CPU cache hierarchy** in drastically different ways. If your code ignores how the hardware fetches data from memory, the CPU spends most of its time sitting idle, waiting for data rather than computing.

In this self-contained guide, we will start from first principles of computer memory hardware and walk through two progressive optimization techniques to master writing **cache-friendly code**:

1. **Loop Reordering**: Rearranging nested loops to align with memory layout and maximize **Spatial Locality**.
2. **Blocked Matrix Multiplication (Tiling)**: Partitioning large matrices into smaller sub-matrices so data stays hot in the cache, maximizing **Temporal Locality**.

---

## 1. The Hardware Intuition: Why Same Operations $\neq$ Same Speed

To understand why code structure dictates execution speed, we first need to establish four foundational hardware concepts regarding how a CPU reads and writes memory.

### 1.1 The Memory Hierarchy and the Processor-Memory Gap

Modern computer systems organize storage into a **memory hierarchy**, balancing speed, capacity, and cost per byte:

- **L0 — CPU Registers**: Built directly into the processor core. Access takes **$\approx 1$ clock cycle**, but capacity is tiny (hundreds of bytes).
- **L1, L2, and L3 Caches (SRAM)**: Small, fast, hardware-managed memories on the CPU chip. For example, on a typical Intel Core i7 processor:
  - **L1 Data Cache**: 32 KB per core, **$\approx 4$ cycles** access time.
  - **L2 Unified Cache**: 256 KB per core, **$\approx 10$ cycles** access time.
  - **L3 Unified Cache**: 8 MB shared across cores, **$\approx 40\text{--}75$ cycles** access time.
- **L4 — Main Memory (DRAM)**: Large capacity (gigabytes), inexpensive per byte, but very slow — typically **50–200 clock cycles** per access.

Because accessing main memory is roughly **$100\times$ slower** than accessing an L1 cache or register, keeping frequently used data inside the cache is critical for performance.

### 1.2 Cache Lines (Blocks) and the Two Types of Locality

Hardware does not transfer data between main memory and the cache one byte or one variable at a time. Instead, data is copied in fixed-size chunks called **cache blocks** or **cache lines** (typically **32 bytes** or **64 bytes** on modern processors).

When the CPU requests a memory address:
- **Cache Hit**: The data is already in the cache and is delivered immediately (e.g., 1–4 cycles).
- **Cache Miss**: The data is not in the cache. The CPU stalls (pauses execution), fetches the entire cache block containing the requested address from main memory, places it into the cache (evicting an older block if necessary), and then resumes.

Because an entire block of adjacent bytes is loaded on every miss, programs achieve high performance by exploiting the **Principle of Locality**:

1. **Spatial Locality**: If a memory location is referenced, nearby memory locations are likely to be referenced soon. Accessing memory sequentially with a **stride of 1 (Stride-1)** ensures that once a cache line is loaded, the subsequent elements in that same line are already waiting in the cache.
2. **Temporal Locality**: If a memory location is referenced, it is likely to be referenced again in the near future. Reusing a variable or array element as many times as possible before it gets evicted from the cache dramatically reduces slow main memory fetches.

### 1.3 How C Stores 2D Arrays: Row-Major Order

In C and C++, multidimensional arrays are stored in main memory in **row-major order** — meaning the elements of each row are laid out contiguously in memory, one row after another.

Consider an $N \times N$ matrix `a` of `double`-precision floating-point numbers (each `double` is **8 bytes**), running on a system with a **32-byte cache block** (which holds $32 / 8 = 4$ `double`s):

- **Row-wise traversal** (`a[i][0]`, `a[i][1]`, `a[i][2]`, ...): Visits adjacent memory addresses sequentially (**Stride-1**). The access to `a[i][0]` triggers a cache miss and loads a 32-byte block containing `a[i][0]` through `a[i][3]`. The next three accesses (`[1]`, `[2]`, `[3]`) are guaranteed **cache hits**. This yields an average of **$1 / 4 = 0.25$ misses per access**.
- **Column-wise traversal** (`a[0][j]`, `a[1][j]`, `a[2][j]`, ...): Each step jumps over an entire row of $N$ elements (**Stride- $N$**). When $N$ is large, every single access lands in a completely different cache block. The extra three `double`s brought into the cache on each miss are never used before the line is evicted, resulting in **$1.0$ miss per access (a 100% miss rate)**.

> **Why Do We Measure "Miss Rate" Instead of "Hit Rate"?**
> Because a cache miss (~100 cycles) is two orders of magnitude slower than a cache hit (~1 cycle), even small changes in the miss rate cause dramatic performance swings. Suppose a hit takes 1 cycle and a miss penalty is 100 cycles:
> - At a **97% hit rate** (3% miss rate), the average memory access time is $1 + 0.03 \times 100 = \mathbf{4\text{ cycles}}$.
> - At a **99% hit rate** (1% miss rate), the average memory access time drops to $1 + 0.01 \times 100 = \mathbf{2\text{ cycles}}$ — **twice as fast!**
>
> Therefore, our primary goal in performance engineering is to **minimize cache misses in the innermost loops**, where the bulk of execution time is spent.

### 1.4 Visualizing Locality: The Memory Mountain

Computer scientists visualize the combined impact of spatial and temporal locality using a 3D surface called the **Memory Mountain**, which plots **read throughput (MB/s)** against **access stride** (spatial locality) and **working set size** (temporal locality):

- **Ridges of Temporal Locality**: When the working set size is small enough to fit inside L1 (e.g., $\le 32\text{ KB}$), L2 ($\le 256\text{ KB}$), or L3 ($\le 8\text{ MB}$), read throughput stays on high, flat plateaus. Once the data exceeds L3 capacity, throughput plunges down to main memory speeds.
- **Slopes of Spatial Locality**: At any fixed working set size, increasing the stride from `s1` (Stride-1) to `s11` causes throughput to slide down a steep slope because fewer useful bytes are extracted per fetched cache line.

---

## 2. Case Study 1: Loop Reordering (Optimizing Spatial Locality)

Now let us apply these hardware principles to multiplying two $N \times N$ matrices of `double`s: $C = A \times B$.

### 2.1 Analytical Model and Assumptions

To compare different loop structures quantitatively, we use the standard analytical model from Bryant & O'Hallaron (*Computer Systems: A Programmer's Perspective*):

- **Element Size**: `sizeof(double) = 8` bytes.
- **Cache Block Size**: $B = 32$ bytes (holds **4 `double`s** per cache line).
- **Matrix Size**: $N$ is very large, such that $1/N \approx 0$ and the cache cannot hold multiple entire rows simultaneously.
- **Focus**: A triple-nested loop over indices `i`, `j`, and `k` has $3! = 6$ possible permutations. Since the innermost loop executes $N^3$ times, we evaluate each permutation by counting the **average cache misses per innermost loop iteration**.

```mermaid
flowchart LR
    subgraph MatrixC ["Matrix C (i, j)"]
        direction TB
        C_cell["c[i][j] (Accumulated result)"]
    end
    subgraph MatrixA ["Matrix A (i, k)"]
        direction LR
        A_row["Row i (k varies: Stride-1)"]
    end
    subgraph MatrixB ["Matrix B (k, j)"]
        direction TB
        B_col["Column j (k varies: Stride-N)"]
    end
    MatrixA -- "Row-wise scan" --> MatrixC
    MatrixB -- "Column-wise scan" --> MatrixC
```

### 2.2 Analyzing the Three Families of Loop Permutations

Depending on how matrices $A$, $B$, and $C$ are accessed inside the innermost loop, the 6 permutations fall into three distinct performance classes.

#### Class 1: `ijk` and `jik` (The Textbook Baseline)

This is the direct translation of the mathematical dot-product definition ("row times column"):

```c
/* ijk version */
for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
        double sum = 0.0;
        for (int k = 0; k < n; k++) {
            sum += a[i][k] * b[k][j];
        }
        c[i][j] = sum;
    }
}
```

- **Innermost Loop (`k` loop) Memory Analysis**:
  - `sum`: Held in a CPU register throughout the `k` loop $\rightarrow$ **0 memory accesses, 0.0 misses**.
  - `a[i][k]`: `i` is fixed while `k` increments by 1 $\rightarrow$ **Row-wise access (Stride-1)** $\rightarrow$ **$1/4 = \mathbf{0.25}$ misses/iter**.
  - `b[k][j]`: `j` is fixed while `k` increments by 1 $\rightarrow$ **Column-wise access (Stride- $N$)** $\rightarrow$ **$\mathbf{1.00}$ miss/iter**.
- **Total Misses per Inner Iteration**: $0.25 + 1.00 = \mathbf{1.25\text{ misses/iter}}$.
*(Note: `jik` swaps only the outer two loops; its innermost `k` loop has the exact same access pattern and miss count.)*

#### Class 2: `kij` and `ikj` (Eliminating Column-Wise Access)

What happens if we move the `k` loop outward so that `j` becomes the innermost loop? Instead of computing one final dot product at a time, we take a single element `a[i][k]` and multiply it across an entire row of `B`, accumulating partial products into a row of `C`:

```c
/* kij version */
for (int k = 0; k < n; k++) {
    for (int i = 0; i < n; i++) {
        double r = a[i][k];  // Hoisted into a CPU register for the entire j-loop
        for (int j = 0; j < n; j++) {
            c[i][j] += r * b[k][j];
        }
    }
}
```

- **Innermost Loop (`j` loop) Memory Analysis**:
  - `r` (`a[i][k]`): Invariant during the `j` loop, so it is loaded once into a register $\rightarrow$ **0.0 misses**.
  - `b[k][j]`: `k` is fixed while `j` increments by 1 $\rightarrow$ **Row-wise access (Stride-1)** $\rightarrow$ **$\mathbf{0.25}$ misses/iter**.
  - `c[i][j]`: `i` is fixed while `j` increments by 1 $\rightarrow$ **Row-wise access (Stride-1)** $\rightarrow$ **$\mathbf{0.25}$ misses/iter**.
- **Total Misses per Inner Iteration**: $0.25 + 0.25 = \mathbf{0.50\text{ misses/iter}}$.
*(Note: `ikj` shares the exact same innermost `j` loop and achieves the same **0.50 misses/iter**.)*

> **Wait — Doesn't `kij` Add a Memory Store (`c[i][j] += ...`) in the Inner Loop?**
> Yes, `kij` performs **2 loads and 1 store** per iteration, whereas `ijk` performs **2 loads and 0 stores**. However, modern CPUs use **write-back** caches with **write-allocate** policies and hardware **write buffers**. Writes to cached lines happen asynchronously in the background without stalling the CPU pipeline, whereas a read miss forces the processor to stall until data arrives from DRAM. Cutting read misses from 1.25 down to 0.50 yields a massive net speedup.

#### Class 3: `jki` and `kji` (The Anti-Pattern: Double Column Access)

Placing `i` in the innermost loop produces the worst possible spatial locality:

```c
/* jki version */
for (int j = 0; j < n; j++) {
    for (int k = 0; k < n; k++) {
        double r = b[k][j];  // Hoisted into a register
        for (int i = 0; i < n; i++) {
            c[i][j] += a[i][k] * r;
        }
    }
}
```

- **Innermost Loop (`i` loop) Memory Analysis**:
  - `r` (`b[k][j]`): Held in a register $\rightarrow$ **0.0 misses**.
  - `a[i][k]`: `k` is fixed while `i` increments by 1 $\rightarrow$ **Column-wise access (Stride- $N$)** $\rightarrow$ **$\mathbf{1.00}$ miss/iter**.
  - `c[i][j]`: `j` is fixed while `i` increments by 1 $\rightarrow$ **Column-wise access (Stride- $N$)** $\rightarrow$ **$\mathbf{1.00}$ miss/iter**.
- **Total Misses per Inner Iteration**: $1.00 + 1.00 = \mathbf{2.00\text{ misses/iter}}$.
*(Note: `kji` shares the exact same innermost `i` loop and suffers the same **2.00 misses/iter**.)*

### 2.3 Side-by-Side Comparison of All 6 Permutations

The table below summarizes the inner-loop behavior alongside empirical measurements on an Intel Core i7 for large matrices (e.g., $N = 700$):

| Loop Order | Inner-Loop Access Pattern ($A$ / $B$ / $C$) | Inner-Loop Memory Ops | Avg. Misses / Iter | Measured Cycles / Iter (Large $N$) |
| :--- | :--- | :--- | :---: | :--- |
| **`kij` / `ikj`** | $A$ fixed, $B$ row-wise, $C$ row-wise | 2 loads, 1 store | **0.50** | **Best ($\approx 2$ cycles)** |
| **`ijk` / `jik`** | $A$ row-wise, $B$ col-wise, $C$ fixed | 2 loads, 0 stores | **1.25** | **Moderate ($\approx 20\text{--}25$ cycles)** |
| **`jki` / `kji`** | $A$ col-wise, $B$ fixed, $C$ col-wise | 2 loads, 1 store | **2.00** | **Worst ($\approx 60\text{--}70$ cycles)** |

> **The Limitation of Loop Reordering:**
> Simply changing the nesting order of three `for` loops speeds up execution by **more than $30\times$** ($\approx 65$ cycles down to $\approx 2$ cycles per iteration)! However, loop reordering **only optimizes spatial locality**. When $N$ grows very large, entire rows and columns still exceed the cache capacity and get evicted before they can be reused in later outer-loop iterations. To unlock the next level of performance, we must exploit **temporal locality**.

---

## 3. Case Study 2: Blocked Matrix Multiplication (Optimizing Temporal Locality)

To prevent data from being evicted before we finish reusing it, we introduce one of the most important techniques in high-performance computing: **Blocking** (also known as **Loop Tiling**).

### 3.1 Why Matrix Multiplication Has Inherent Temporal Locality

Compare the amount of data stored in memory with the amount of computation performed in an $N \times N$ matrix multiplication:

- **Total Memory Footprint**: Matrices $A$, $B$, and $C$ contain $3N^2$ elements in total $\rightarrow$ **$O(N^2)$ data**.
- **Total Arithmetic Operations**: Computing all $N^2$ entries requires $N^3$ multiplications and $N^3$ additions ($2N^3$ flops) $\rightarrow$ **$O(N^3)$ operations**.

Because $O(N^3)$ operations are performed on $O(N^2)$ data, **every matrix element is mathematically reused $O(N)$ times!**

Yet, in unblocked matrix multiplication, the cache fails to capture this reuse. Let us trace why using a modern **64-byte cache line** (which holds **8 `double`s**) and a cache capacity $C \ll N$ (measured in `double`s):

1. To compute a single output element `c[0][0]`, the CPU scans Row 0 of $A$ ($N/8$ misses) and Column 0 of $B$ ($N$ misses), incurring $N/8 + N = \frac{9}{8}N$ cache misses.
2. Because $N$ is much larger than the cache size $C$, scanning all $N$ rows of Column 0 of $B$ fills the cache and **evicts the earlier elements of Column 0** before the scan even finishes.
3. When the algorithm moves to compute `c[0][1]` or `c[1][0]`, it must re-fetch the exact same elements of $A$ and $B$ from main memory all over again, incurring another $\frac{9}{8}N$ misses!
4. Across all $N^2$ output elements, the unblocked code suffers:

$$\text{Total Misses (Unblocked)} = \frac{9}{8}N \times N^2 = \frac{9}{8}N^3$$

### 3.2 The Core Idea Behind Blocking (Tiling)

If an entire row and column cannot fit in the cache simultaneously, **blocking** solves the problem by dividing and conquering.

We partition each $N \times N$ matrix into smaller $b \times b$ square sub-matrices called **blocks** or **tiles** (where $b$ is the **blocking factor**, distinct from the hardware cache line size).

```mermaid
flowchart TD
    Step1["1. Load Tiles: Fetch one b x b tile of A and one b x b tile of B into the cache"]
    Step2["2. Maximize Reuse: Perform all b^3 multiply-adds between these two hot tiles, accumulating into a b x b tile of C"]
    Step3["3. Advance: Discard the finished A and B tiles, load the next pair of b x b tiles, and repeat"]
    Step1 --> Step2 --> Step3
```

By choosing $b$ small enough that three $b \times b$ tiles (one each from $A$, $B$, and $C$) fit inside the cache at the same time, every element loaded into the cache is **reused $b$ times** inside the tile before being evicted.

### 3.3 Blocked Matrix Multiplication Code (6 Nested Loops)

In C, blocking transforms the 3-level nested loop into a **6-level nested loop**. Notice that matrices are stored as flat 1D arrays (`a[i * n + j]`), which is standard practice in high-performance C code to guarantee contiguous memory allocation:

```c
/* Blocked matrix multiplication:
 * Assumes `c` is zero-initialized before calling, and tile size `b`
 * divides matrix dimension `n` evenly (otherwise remainder/cleanup loops
 * are needed to avoid out-of-bounds access).
 */
void mmm_blocked(double *a, double *b_mat, double *c, int n, int b) {
    /* Outer 3 loops: step across b x b tiles */
    for (int i = 0; i < n; i += b) {
        for (int j = 0; j < n; j += b) {
            for (int k = 0; k < n; k += b) {

                /* Inner 3 loops: perform a b x b mini matrix multiplication in cache */
                for (int i1 = i; i1 < i + b; i1++) {
                    for (int j1 = j; j1 < j + b; j1++) {
                        for (int k1 = k; k1 < k + b; k1++) {
                            c[i1 * n + j1] += a[i1 * n + k1] * b_mat[k1 * n + j1];
                        }
                    }
                }

            }
        }
    }
}
```

> **Real-World Engineering Tip:**
> For clarity, the inner 3 loops above are written in `i1-j1-k1` order. In production linear algebra libraries (such as OpenBLAS or Intel MKL), engineers combine **both** optimizations: they use blocking on the outer loops to maximize **temporal locality** across tiles, and reorder the inner mini-loops to `i1-k1-j1` or `k1-i1-j1` (plus SIMD vectorization) to maximize **spatial locality** within each tile.

### 3.4 Quantitative Miss Analysis: Unblocked vs. Blocked

Let us derive the exact number of cache misses for the blocked algorithm under the same hardware assumptions: a **64-byte cache block** (holding **8 `double`s**) and a cache capacity of $C$ `double`s ($C \ll N$).

1. **The Cache Capacity Constraint**:
   To ensure that the active $b \times b$ tiles of $A$, $B$, and $C$ remain resident in the cache without evicting one another during a mini-multiplication, their combined footprint must be smaller than the cache size:

   $$3b^2 < C$$

2. **Cost to Load One $b \times b$ Tile**:
   A single $b \times b$ tile contains $b^2$ `double`s. Because each 64-byte cache line holds 8 consecutive `double`s, loading one tile into the cache incurs:

   $$\frac{b^2}{8}\text{ cache misses}$$

3. **Cost to Compute One Output Tile of $C$**:
   Matrix $C$ consists of $(N/b) \times (N/b)$ output tiles. To completely compute one $b \times b$ output tile of $C$, the `k` loop steps through $N/b$ pairs of input tiles — one $b \times b$ tile from the corresponding row of $A$ and one $b \times b$ tile from the corresponding column of $B$ at each step — loading a total of $2N/b$ input tiles (while the $C$ tile remains pinned in cache). Thus, computing a single output tile incurs:

   $$\frac{2N}{b} \times \frac{b^2}{8} = \frac{Nb}{4}\text{ misses per output tile}$$

4. **Total Cache Misses Across the Entire Matrix**:
   Multiplying the misses per output tile by the $(N/b)^2$ output tiles in matrix $C$ gives the total miss count:

   $$\text{Total Misses (Blocked)} = \frac{Nb}{4} \times \left(\frac{N}{b}\right)^2 = \frac{N^3}{4b}$$

#### The Dramatic Impact of Blocking

| Implementation | Arithmetic Operations | Total Cache Misses | Leading Memory Miss Constant |
| :--- | :---: | :---: | :---: |
| **Unblocked Code** | $O(N^3)$ | $\frac{9}{8}N^3$ | $\frac{9}{8} = 1.125$ |
| **Blocked Code** | $O(N^3)$ | $\frac{1}{4b}N^3$ | $\frac{1}{4b}$ |

Both algorithms perform $O(N^3)$ arithmetic operations, but blocking shrinks the leading constant on memory misses from $\frac{9}{8}$ down to $\frac{1}{4b}$!

For example, if your L1/L2 cache allows a tile size of $b = 32$, the reduction in total cache misses is:

$$\frac{\frac{9}{8}N^3}{\frac{1}{4 \times 32}N^3} = \frac{9/8}{1/128} = \mathbf{144\times\text{ fewer cache misses!}}$$

> **Why Not Make the Tile Size $b$ as Large as Possible?**
> Because of the hard constraint **$3b^2 < C$**. You should pick the largest tile size $b$ such that three $b \times b$ tiles comfortably fit inside your target cache level. If $b$ exceeds this threshold ($3b^2 > C$), the tiles will thrash — evicting each other from the cache mid-computation — and temporal locality collapses.

---

## 4. Rules of Thumb for Cache-Friendly Code

Cache memories have a massive impact on real-world software performance, and you can design your algorithms to exploit them systematically:

1. **Focus on the Innermost Loops ("Make the common case go fast")**: The overwhelming majority of memory references occur inside the innermost loops. Always analyze and optimize inner-loop access patterns first.
2. **Maximize Spatial Locality with Stride-1 Access**: Traverse data structures in the exact order they are laid out in memory (such as row-by-row for C/C++ arrays) so that every byte fetched in a cache line is put to work.
3. **Maximize Temporal Locality via Register Reuse and Blocking**: Once data is fetched from slow main memory into registers or caches, perform as much computation on it as possible before it gets evicted — by hoisting loop-invariant variables into registers and tiling large datasets into cache-sized $b \times b$ blocks.
