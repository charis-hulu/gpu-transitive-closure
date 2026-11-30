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

**Run:**

```bash
./my_tc                        # built-in 5-edge example: 9 paths in 3 rounds
./my_tc data/data_7035.txt     # one graph file: one edge per line, "source target"
```

The last lines of the output give the result, the GPU loop time, the CPU time and `CPU check: ... -> CORRECT`.

## Results

NVIDIA RTX 4070 Laptop GPU (8 GB), CUDA 13.4, Windows 11; Intel Core i9-13900H. Built with `nvcc -O3`. GPU time = the iteration loop (file reading and index build excluded); CPU = single-threaded depth-first search in the same program. Each number is the fastest of 3 runs. All 13 results match the CPU check. Full data: [`results/benchmark.csv`](results/benchmark.csv) (fastest runs) and [`results/runs.csv`](results/runs.csv) (every run, with GPU temperatures).

![GPU vs CPU time per graph](results/gpu_vs_cpu.png)

| Graph | Edges | TC paths | Rounds | GPU (ms) | CPU (ms) | Faster |
|---|---:|---:|---:|---:|---:|---|
| wiki-Vote | 103,689 | 11,947,132 | 10 | 616.5 | 283.9 | CPU 2.2× |
| ego-Facebook | 88,234 | 2,508,102 | 17 | 148.8 | 66.1 | CPU 2.3× |
| CA-HepTh | 51,971 | 74,619,885 | 18 | 1,231.7 | 1,931.4 | **GPU 1.6×** |
| p2p-Gnutella09 | 26,013 | 21,402,960 | 20 | 288.9 | 297.4 | about equal |
| p2p-Gnutella04 | 39,994 | 47,059,527 | 26 | 729.3 | 802.3 | about equal |
| cti | 48,232 | 6,859,653 | 53 | 196.8 | 40.9 | CPU 4.8× |
| TG.cedge (road) | 23,874 | 481,121 | 58 | 38.9 | 4.1 | CPU 9.5× |
| OL.cedge (road) | 7,035 | 146,120 | 64 | 23.3 | 0.9 | CPU 26× |
| fe_sphere (mesh) | 49,152 | 78,557,912 | 188 | 4,244.7 | 855.9 | CPU 5.0× |
| fe_body (mesh) | 163,734 | 156,120,489 | 188 | 9,411.7 | 2,425.9 | CPU 3.9× |
| cal.cedge (road) | 21,693 | 501,755 | 195 | 123.9 | 2.8 | CPU 44× |
| SF.cedge (road) | 223,001 | 80,498,014 | 287 | 6,334.7 | 823.3 | CPU 7.7× |
| luxembourg_osm (road) | 119,666 | 5,022,084 | 426 | 979.7 | 27.8 | CPU 35× |

**Finding: depth decides how far the GPU falls behind.** At this scale an optimized CPU search is hard to beat. On graphs that close in 10–26 rounds the GPU keeps up: it wins on CA-HepTh (1.6×) and ties on both p2p-Gnutella graphs. On graphs that need 53+ rounds the CPU is 3.9–44× faster. Every round, the GPU code re-merges the whole known set (`set_difference` reads it, `set_union` rewrites it) and pays fixed costs (allocations, kernel launches, a host sync), so its work grows with *rounds × result size*. The CPU search visits each reachable pair once, however deep the graph. CA-HepTh and fe_sphere show it cleanly: nearly the same closure size (75M vs 79M paths), but 18 vs 188 rounds, and the GPU takes 3.4× longer on fe_sphere while the CPU is faster on it. The obvious next step is to stop re-merging the full result every round.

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
