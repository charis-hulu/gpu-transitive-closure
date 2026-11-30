// cpu_seminaive.cpp - the same semi-naive transitive closure as my_tc.cu, on one CPU thread.
//
// Every step mirrors the GPU loop in my_tc.cu, with std:: algorithms in place of Thrust and plain
// loops in place of kernels, so the two can be compared on the same algorithm.
//
// Build (MSVC):  cl /O2 /EHsc /std:c++17 cpu_seminaive.cpp
// Run:           cpu_seminaive.exe data/data_7035.txt

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

struct Path {
    int from;
    int to;
};

inline bool operator<(const Path &a, const Path &b) {
    return a.from < b.from || (a.from == b.from && a.to < b.to);
}
inline bool operator==(const Path &a, const Path &b) {
    return a.from == b.from && a.to == b.to;
}

std::vector<Path> load_edges(int argc, char **argv) {
    if (argc < 2) return {{3, 4}, {1, 2}, {4, 5}, {1, 3}, {2, 4}, {2, 4}};
    FILE *file = fopen(argv[1], "r");
    if (file == nullptr) {
        printf("Cannot open %s\n", argv[1]);
        exit(1);
    }
    std::vector<Path> edges;
    Path p;
    while (fscanf(file, "%d %d", &p.from, &p.to) == 2) edges.push_back(p);
    fclose(file);
    return edges;
}

int main(int argc, char **argv) {
    std::vector<Path> edges = load_edges(argc, argv);

    // Prep: sort and drop duplicate edges
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

    // Prep: index the edges by where they start (count out-degrees, then exclusive scan)
    int max_node = 0;
    for (const Path &e : edges) max_node = std::max(max_node, std::max(e.from, e.to));
    std::vector<int> out_degree(max_node + 2, 0), start(max_node + 2, 0);
    for (const Path &e : edges) out_degree[e.from]++;
    std::exclusive_scan(out_degree.begin(), out_degree.end(), start.begin(), 0);

    // The loop, timed like the GPU loop in my_tc.cu
    auto time_begin = std::chrono::high_resolution_clock::now();
    std::vector<Path> known = edges;   // every path found so far (sorted)
    std::vector<Path> delta = edges;   // the paths that were new last round
    int round = 0;

    while (true) {
        round++;
        size_t n = delta.size();

        // Extend, pass 1 + scan: how many longer paths each new path makes, and where they go
        std::vector<long long> counts(n), offsets(n);
        for (size_t i = 0; i < n; i++) {
            int b = delta[i].to;
            counts[i] = start[b + 1] - start[b];
        }
        long long total = std::accumulate(counts.begin(), counts.end(), 0LL);
        std::exclusive_scan(counts.begin(), counts.end(), offsets.begin(), 0LL);

        // Extend, pass 2: write (a -> c) for every edge (b -> c)
        std::vector<Path> found(total);
        for (size_t i = 0; i < n; i++) {
            int a = delta[i].from, b = delta[i].to;
            long long out = offsets[i];
            for (int k = start[b]; k < start[b + 1]; k++) found[out++] = Path{a, edges[k].to};
        }

        // Clean up: sort, then drop duplicates
        std::sort(found.begin(), found.end());
        found.erase(std::unique(found.begin(), found.end()), found.end());

        // Merge: keep only the truly new paths, then add them to what we know
        std::vector<Path> new_delta(found.size());
        new_delta.erase(std::set_difference(found.begin(), found.end(), known.begin(), known.end(),
                                            new_delta.begin()), new_delta.end());
        std::vector<Path> new_known(known.size() + new_delta.size());
        new_known.erase(std::set_union(known.begin(), known.end(), new_delta.begin(), new_delta.end(),
                                       new_known.begin()), new_known.end());

        known.swap(new_known);
        delta.swap(new_delta);

        // Check: nothing new means we are done
        if (delta.empty()) break;
    }

    auto time_end = std::chrono::high_resolution_clock::now();
    double seconds = std::chrono::duration<double>(time_end - time_begin).count();
    printf("transitive closure: %zu paths in %d rounds\n", known.size(), round);
    printf("loop time: %.4f s\n", seconds);
    return 0;
}
