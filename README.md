# GPU Transitive Closure (CUDA, semi-naïve)

A from-scratch CUDA implementation of **transitive closure** (TC): given a directed graph, find every pair of nodes connected by a path. It follows the idea of *Towards Iterative Relational Algebra on the GPU* (Shovon, Gilray, Micinski, Kumar, USENIX ATC 2023), written as one small, readable file: [`my_tc.cu`](my_tc.cu).

## How it works

TC is computed in rounds. Each round extends the paths found in the previous round by one edge, until a round finds nothing new (**semi-naïve evaluation**: only new paths are extended).

| Step | What happens | GPU building blocks |
|---|---|---|
| Prep (once) | Sort and de-duplicate the edges, then build an index so the edges leaving node `b` are `edges[start[b] .. start[b+1])` | kernel `count_out_degree` (`atomicAdd`), `thrust::exclusive_scan` |
| 1. Extend | One thread per new path `(a, b)`: for every edge `(b, c)`, produce `(a, c)`. Two passes (count, scan, write) so each thread writes its own slice, with no atomics | kernels `count_extensions`, `write_extensions`, `thrust::reduce`, `thrust::exclusive_scan` |
| 2. Clean up | Sort the new paths so duplicates sit side by side, keep one of each | `thrust::sort`, `thrust::unique` |
| 3. Merge | Keep only paths not already known (the next round's input), add them to the known set | `thrust::set_difference`, `thrust::set_union` |
| 4. Check | Stop when a round finds nothing new | — |

Unlike the paper, which uses a hash table for the edge lookup, this version uses a sorted edge list plus an offset array. That works because node IDs are small integers.

The program also checks its answer against a simple CPU depth-first search (graphs up to 250k edges) and times both.

[`cpu_seminaive.cpp`](cpu_seminaive.cpp) runs the **same semi-naïve algorithm on one CPU core** (`std::sort`, `std::unique`, `std::set_difference`, `std::set_union` in place of Thrust), so the GPU can also be compared against the same algorithm, not only against DFS.

## Build and run

Requires an NVIDIA GPU and the CUDA Toolkit (C++17; tested with CUDA 13.4).

**Windows** (Visual Studio Build Tools; CUDA 13's Thrust needs MSVC's conforming preprocessor):

```powershell
$vc = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cmd /c "`"$vc`" && nvcc -O3 my_tc.cu -o my_tc.exe -std=c++17 -arch=native -Xcompiler `"/Zc:preprocessor /EHsc`""
```

**Linux:**

```bash
nvcc -O3 my_tc.cu -o my_tc -std=c++17 -arch=native
```

Keep `-O3`: without it, nvcc compiles the host code (including the CPU check) without optimization.

**CPU semi-naïve baseline** (plain C++17, no CUDA):

```bash
cl /O2 /EHsc /std:c++17 cpu_seminaive.cpp      # Windows (MSVC)
g++ -O3 -std=c++17 cpu_seminaive.cpp -o cpu_seminaive   # Linux
```

**Run:**

```bash
./my_tc                        # built-in 5-edge example: 9 paths in 3 rounds
./my_tc data/data_7035.txt     # one graph file: one edge per line, "source target"
```

The last lines of the output give the result, the GPU loop time, the CPU time and `CPU check: ... -> CORRECT`. `cpu_seminaive` takes the same arguments and prints the result and its loop time.

## Results

NVIDIA RTX 4070 Laptop GPU (8 GB), CUDA 13.4, Windows 11; Intel Core i9-13900H. Three versions, all single program runs:

- **GPU**: `my_tc.cu` (semi-naïve), built with `nvcc -O3`.
- **CPU semi-naïve**: `cpu_seminaive.cpp`, the same algorithm on one core, built with `cl /O2`.
- **CPU DFS**: the depth-first search check inside `my_tc.cu`, one core.

GPU and CPU semi-naïve times cover the iteration loop (file reading and index build excluded). Each number is the fastest of 3 runs. All three versions find the same number of paths on all 13 graphs. Full data: [`results/benchmark.csv`](results/benchmark.csv) (fastest runs), [`results/runs.csv`](results/runs.csv) (every GPU + DFS run, with GPU temperatures) and [`results/cpu_seminaive.csv`](results/cpu_seminaive.csv) (every CPU semi-naïve run).

![Time per graph: GPU, CPU semi-naive, CPU DFS](results/times_bars.png)

| Graph | Rounds | TC paths | GPU (ms) | CPU semi-naïve (ms) | CPU DFS (ms) | GPU vs same algorithm | GPU vs DFS |
|---|---:|---:|---:|---:|---:|---|---|
| wiki-Vote | 10 | 11,947,132 | 616.5 | 14,081.0 | 283.9 | GPU 22.8× | DFS 2.2× |
| ego-Facebook | 17 | 2,508,102 | 148.8 | 2,551.5 | 66.1 | GPU 17.1× | DFS 2.3× |
| CA-HepTh | 18 | 74,619,885 | 1,231.7 | 33,218.5 | 1,931.4 | GPU 27.0× | **GPU 1.6×** |
| p2p-Gnutella09 | 20 | 21,402,960 | 288.9 | 4,896.4 | 297.4 | GPU 16.9× | about equal |
| p2p-Gnutella04 | 26 | 47,059,527 | 729.3 | 14,736.4 | 802.3 | GPU 20.2× | about equal |
| cti | 53 | 6,859,653 | 196.8 | 1,386.3 | 40.9 | GPU 7.0× | DFS 4.8× |
| TG.cedge (road) | 58 | 481,121 | 38.9 | 81.9 | 4.1 | GPU 2.1× | DFS 9.5× |
| OL.cedge (road) | 64 | 146,120 | 23.3 | 26.3 | 0.9 | GPU 1.1× | DFS 26× |
| fe_sphere (mesh) | 188 | 78,557,912 | 4,244.7 | 42,007.1 | 855.9 | GPU 9.9× | DFS 5.0× |
| fe_body (mesh) | 188 | 156,120,489 | 9,411.7 | 99,649.0 | 2,425.9 | GPU 10.6× | DFS 3.9× |
| cal.cedge (road) | 195 | 501,755 | 123.9 | 226.6 | 2.8 | GPU 1.8× | DFS 44× |
| SF.cedge (road) | 287 | 80,498,014 | 6,334.7 | 57,535.0 | 823.3 | GPU 9.1× | DFS 7.7× |
| luxembourg_osm (road) | 426 | 5,022,084 | 979.7 | 6,176.1 | 27.8 | GPU 6.3× | DFS 35× |

**Findings.**

1. **The GPU accelerates the algorithm on every graph:** 17–27× faster than the same semi-naïve code on one CPU core on the five shallow graphs (10–26 rounds), 1.1–11× on the eight deep ones.
2. **The algorithm itself is costly:** on the CPU, semi-naïve evaluation takes 16–222× longer than DFS, most on deep graphs (81× on cal.cedge, 222× on luxembourg_osm).
3. **The GPU beats DFS only where (1) outweighs (2)**, since GPU-over-DFS = speedup ÷ extra work. That happens once, on CA-HepTh (27× vs 17×, a 1.6× win). The p2p graphs roughly cancel, and DFS is 2.2–44× faster on the other ten graphs.

![GPU speedup vs extra work of semi-naive](results/speedup_vs_overhead.png)

**Why depth matters.** Each GPU round pays fixed costs (allocations, about eight kernel and Thrust launches, a host sync) that small rounds cannot hide, and it re-merges the *whole* known set (`set_difference` reads it, `set_union` rewrites it), so the work grows with *rounds × result size*. DFS visits each reachable pair once, however deep the graph. CA-HepTh and fe_sphere show it cleanly: nearly the same closure size (75M vs 79M paths), but 18 vs 188 rounds, and the GPU takes 3.4× longer on fe_sphere while DFS is faster on it. The obvious next step is to stop re-merging the full result every round.

## Data

`data/` holds the 13 graph files used above, named `data_<edges>.txt`, copied from the dataset folder of [harp-lab/usenixATC23](https://github.com/harp-lab/usenixATC23). That repository collects them from public sources such as [SNAP](https://snap.stanford.edu/data/) and the [SuiteSparse Matrix Collection](https://sparse.tamu.edu/).

| File | Graph | File | Graph |
|---|---|---|---|
| `data_7035.txt` | OL.cedge | `data_51971.txt` | CA-HepTh |
| `data_21693.txt` | cal.cedge | `data_88234.txt` | ego-Facebook |
| `data_23874.txt` | TG.cedge | `data_103689.txt` | wiki-Vote |
| `data_26013.txt` | p2p-Gnutella09 | `data_119666.txt` | luxembourg_osm |
| `data_39994.txt` | p2p-Gnutella04 | `data_163734.txt` | fe_body |
| `data_48232.txt` | cti | `data_223001.txt` | SF.cedge |
| `data_49152.txt` | fe_sphere | | |

## Reference

A. R. Shovon, T. Gilray, K. Micinski, S. Kumar. *Towards Iterative Relational Algebra on the GPU.* USENIX ATC 2023.
