#include <thrust/scan.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <thrust/copy.h>
#include <thrust/reduce.h>
#include <thrust/set_operations.h>
#include <chrono>

// A path: from -> to. An edge is just a path of length one.
struct Path {
    int from;
    int to;
};

// Order paths by `from`, then by `to`. Thrust's sort uses this.
__host__ __device__ inline bool operator<(const Path &a, const Path &b) {
    return a.from < b.from || (a.from == b.from && a.to < b.to);
}

// Two paths are equal when both ends match. Thrust's unique uses this.
__host__ __device__ inline bool operator==(const Path &a, const Path &b) {
    return a.from == b.from && a.to == b.to;
}

// Read edges from a file. With no file, use the example graph from the slides.
std::vector<Path> load_edges(int argc, char **argv) {
    if (argc < 2) {
        // Deliberately unsorted, and (2,4) appears twice
        return {{3,4}, {1,2}, {4,5}, {1,3}, {2,4}, {2,4}};
    }
    FILE *file = fopen(argv[1], "r");
    if (file == nullptr) {
        printf("Cannot open %s\n", argv[1]);
        exit(1);
    }
    std::vector<Path> edges;
    Path p;
    while (fscanf(file, "%d %d", &p.from, &p.to) == 2) {
        edges.push_back(p);
    }
    fclose(file);
    return edges;
}

// Print a list of paths (at most 20, so big graphs don't flood the screen).
void print_paths(const char *label, const std::vector<Path> &paths) {
    printf("%s (%zu):", label, paths.size());
    for (size_t i = 0; i < paths.size() && i < 20; i++) {
        printf(" (%d,%d)", paths[i].from, paths[i].to);
    }
    if (paths.size() > 20) printf(" ...");
    printf("\n");
}

// Copy a list from the GPU back to the CPU, then print it.
void print_device(const char *label, const thrust::device_vector<Path> &d) {
    std::vector<Path> h(d.size());
    thrust::copy(d.begin(), d.end(), h.begin());
    print_paths(label, h);
}

// One thread per edge: add 1 to the out-degree of the edge's start node.
__global__ void count_out_degree(const Path *edges, int num_edges, int *out_degree) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // this thread's global number
    if (i >= num_edges) return;                      // the last block may have spare threads
    atomicAdd(&out_degree[edges[i].from], 1);
}

// Copy an int list from the GPU back to the CPU, then print it.
void print_ints(const char *label, const thrust::device_vector<int> &d) {
    std::vector<int> h(d.size());
    thrust::copy(d.begin(), d.end(), h.begin());
    printf("%s (%zu):", label, h.size());
    for (size_t i = 0; i < h.size() && i < 20; i++) printf(" %d", h[i]);
    if (h.size() > 20) printf(" ...");
    printf("\n");
}

// Shortcut: the raw GPU pointer of a device_vector, for passing into a kernel.
template <class T> T *raw(thrust::device_vector<T> &v) { return thrust::raw_pointer_cast(v.data()); }

// Extend, pass 1: one thread per new path (a -> b).
// Count the edges leaving b = how many longer paths this thread will make.
__global__ void count_extensions(const Path *delta, int n, const int *start, int *counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int b = delta[i].to;
    counts[i] = start[b + 1] - start[b];
}

// Extend, pass 2: one thread per new path (a -> b).
// For every edge (b -> c), write the longer path (a -> c) into this thread's
// own slice of `found`, which begins at offsets[i].
__global__ void write_extensions(const Path *delta, int n, const Path *edges,
                                 const int *start, const int *offsets, Path *found) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int a = delta[i].from;
    int b = delta[i].to;
    int out = offsets[i];
    for (int k = start[b]; k < start[b + 1]; k++) {
        found[out] = Path{a, edges[k].to};
        out++;
    }
}

// Count reachable pairs the slow, simple way: a depth-first search from every node.
// If this matches the GPU answer, the GPU code is right.
void check_on_cpu(const std::vector<Path> &edges, int max_node, size_t gpu_answer) {
    if (edges.size() > 250000) {
        printf("CPU check skipped (graph too big, it would be slow)\n");
        return;
    }
    auto cpu_begin = std::chrono::high_resolution_clock::now();
    std::vector<std::vector<int>> next(max_node + 1);   // next[v] = nodes one edge away from v
    for (const Path &e : edges) next[e.from].push_back(e.to);

    size_t pairs = 0;
    std::vector<int> seen(max_node + 1, -1);   // seen[v] == s means v was reached from s
    std::vector<int> stack;
    for (int s = 0; s <= max_node; s++) {
        for (int v : next[s])
            if (seen[v] != s) { seen[v] = s; stack.push_back(v); }
        while (!stack.empty()) {
            int v = stack.back();
            stack.pop_back();
            pairs++;                                   // s can reach v
            for (int w : next[v])
                if (seen[w] != s) { seen[w] = s; stack.push_back(w); }
        }
    }
    auto cpu_end = std::chrono::high_resolution_clock::now();
    printf("CPU time: %.4f s\n", std::chrono::duration<double>(cpu_end - cpu_begin).count());
    printf("CPU check: %zu paths -> %s\n", pairs, pairs == gpu_answer ? "CORRECT" : "MISMATCH");
}

int main(int argc, char **argv) {
    std::vector<Path> host_edges = load_edges(argc, argv);
    print_paths("input", host_edges);

    // Copy the edges to the GPU
    thrust::device_vector<Path> edges(host_edges.begin(), host_edges.end());

    // Sort, so equal edges end up next to each other
    thrust::sort(edges.begin(), edges.end());
    print_device("sorted", edges);

    // unique keeps the first of each run of equal edges and returns the new end
    auto new_end = thrust::unique(edges.begin(), edges.end());
    edges.resize(new_end - edges.begin());
    print_device("unique", edges);


    // ---------- Step 3: index the edges by where they start ----------
    int num_edges = edges.size();
    int max_node = 0;
    for (const Path &e : host_edges) max_node = std::max(max_node, std::max(e.from, e.to));

    // One slot per node id 0..max_node, plus one extra slot at the end
    thrust::device_vector<int> out_degree(max_node + 2, 0);
    thrust::device_vector<int> start(max_node + 2, 0);

    int threads = 256;
    int blocks = (num_edges + threads - 1) / threads;   // round up
    count_out_degree<<<blocks, threads>>>(thrust::raw_pointer_cast(edges.data()), num_edges,
                                          thrust::raw_pointer_cast(out_degree.data()));
    print_ints("out_degree", out_degree);

    // Exclusive scan: start[v] = sum of out_degree[0 .. v-1]
    thrust::exclusive_scan(out_degree.begin(), out_degree.end(), start.begin());
    print_ints("start", start);
    printf("last start = %d (should equal the number of edges, %d)\n", (int) start.back(), num_edges);

    // ---------- Step 4: extend every new path by one edge ----------
    // In the first round, the "new" paths are simply the edges.
    thrust::device_vector<Path> delta = edges;
    int n = delta.size();
    printf("n=%d\n",n);

    // Pass 1: how many longer paths will each thread make?
    thrust::device_vector<int> counts(n, 0);
    blocks = (n + threads - 1) / threads;
    count_extensions<<<blocks, threads>>>(raw(delta), n, raw(start), raw(counts));
    print_ints("counts", counts);

    // Scan: the total size, and where each thread's slice of `found` begins
    int total = thrust::reduce(counts.begin(), counts.end(), 0);
    thrust::device_vector<int> offsets(n, 0);
    thrust::exclusive_scan(counts.begin(), counts.end(), offsets.begin());
    print_ints("offsets", offsets);
    printf("total = %d\n", total);

    // Pass 2: write the longer paths
    thrust::device_vector<Path> found(total);
    write_extensions<<<blocks, threads>>>(raw(delta), n, raw(edges), raw(start),
                                          raw(offsets), raw(found));
    print_device("found", found);


    // ---------- Step 5: clean up: sort, then drop duplicates ----------
    // Sort so that twins sit next to each other (Step 6 also needs sorted input)
    thrust::sort(found.begin(), found.end());
    print_device("found sorted", found);

    found.resize(thrust::unique(found.begin(), found.end()) - found.begin());
    print_device("found unique", found);

    // ---------- Step 6: merge into what we know, keep only the truly new ----------
    // Everything we know so far. In the first round, that is just the edges.
    thrust::device_vector<Path> known = edges;

    // new_delta = the paths in `found` that are NOT already in `known`
    thrust::device_vector<Path> new_delta(found.size());
    auto delta_end = thrust::set_difference(found.begin(), found.end(),
                                            known.begin(), known.end(),
                                            new_delta.begin());
    new_delta.resize(delta_end - new_delta.begin());
    print_device("new_delta", new_delta);

    // new_known = known + new_delta, still sorted
    thrust::device_vector<Path> new_known(known.size() + new_delta.size());
    auto known_end = thrust::set_union(known.begin(), known.end(),
                                       new_delta.begin(), new_delta.end(),
                                       new_known.begin());
    new_known.resize(known_end - new_known.begin());
    print_device("new_known", new_known);


    // ---------- Step 7: repeat whole rounds until nothing new is found ----------
    auto time_begin = std::chrono::high_resolution_clock::now();
    // Start again from the edges and loop: extend, clean up, merge, check.
    thrust::device_vector<Path> tc_known = edges;   // every path found so far
    thrust::device_vector<Path> tc_delta = edges;   // the paths that were new last round
    int round = 0;

    while (true) {
        round++;
        int n = tc_delta.size();
        int blocks = (n + threads - 1) / threads;

        // Extend, pass 1 + scan
        thrust::device_vector<int> counts(n, 0);
        count_extensions<<<blocks, threads>>>(raw(tc_delta), n, raw(start), raw(counts));
        int total = thrust::reduce(counts.begin(), counts.end(), 0);
        thrust::device_vector<int> offsets(n, 0);
        thrust::exclusive_scan(counts.begin(), counts.end(), offsets.begin());

        // Extend, pass 2
        thrust::device_vector<Path> found(total);
        if (total > 0) {
            write_extensions<<<blocks, threads>>>(raw(tc_delta), n, raw(edges), raw(start),
                                                  raw(offsets), raw(found));
        }

        // Clean up
        thrust::sort(found.begin(), found.end());
        found.resize(thrust::unique(found.begin(), found.end()) - found.begin());

        // Merge: keep only the truly new paths, then add them to what we know
        thrust::device_vector<Path> new_delta(found.size());
        new_delta.resize(thrust::set_difference(found.begin(), found.end(),
                                                tc_known.begin(), tc_known.end(),
                                                new_delta.begin()) - new_delta.begin());
        thrust::device_vector<Path> new_known(tc_known.size() + new_delta.size());
        new_known.resize(thrust::set_union(tc_known.begin(), tc_known.end(),
                                           new_delta.begin(), new_delta.end(),
                                           new_known.begin()) - new_known.begin());

        // The new lists become the current ones (swap is cheap: no copying)
        tc_known.swap(new_known);
        tc_delta.swap(new_delta);
        printf("round %d: %zu new paths, %zu known\n", round, tc_delta.size(), tc_known.size());

        // Check: nothing new means we are done
        if (tc_delta.empty()) break;
    }
    printf("transitive closure: %zu paths in %d rounds\n", tc_known.size(), round);
    
    // ---------- Step 8: timing and checking the answer ----------
    cudaDeviceSynchronize();   // make sure the GPU has really finished before stopping the clock
    auto time_end = std::chrono::high_resolution_clock::now();
    double seconds = std::chrono::duration<double>(time_end - time_begin).count();
    printf("loop time: %.4f s\n", seconds);

    // Report any GPU error that happened along the way
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) printf("CUDA error: %s\n", cudaGetErrorString(err));

    check_on_cpu(host_edges, max_node, tc_known.size());
    return 0;
}