// the clustering that turns "these notes sound alike" into tracks
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace runo::midi {

// average linkage over an n by n matrix of distances, cut at a height, gives a label per row
inline std::vector<int> average_linkage(std::vector<double> d, int n, double height) {
    std::vector<int>    root(n), size(n, 1), chain;
    std::vector<bool>   gone(n, false);
    std::iota(root.begin(), root.end(), 0);
    auto find = [&](int i) {
        while (root[i] != i) i = root[i] = root[root[i]];
        return i;
    };
    for (int left = n; left > 1; left--) {
        if (chain.empty())
            for (int i = 0; i < n; i++)
                if (!gone[i]) {
                    chain.push_back(i);
                    break;
                }
        int a, b;
        double best;
        for (;;) {
            a            = chain.back();
            b            = chain.size() > 1 ? chain[chain.size() - 2] : -1;
            best         = b >= 0 ? d[(size_t) a * n + b] : std::numeric_limits<double>::infinity();
            const double * row = d.data() + (size_t) a * n;
            for (int i = 0; i < n; i++)
                if (!gone[i] && i != a && row[i] < best) {
                    best = row[i];
                    b    = i;
                }
            if (chain.size() > 1 && b == chain[chain.size() - 2]) break;
            chain.push_back(b);
        }
        chain.resize(chain.size() - 2);
        // b takes a in
        const double sa = size[a], sb = size[b];
        for (int i = 0; i < n; i++)
            if (!gone[i] && i != a && i != b) d[(size_t) i * n + b] = d[(size_t) b * n + i] = (sa * d[(size_t) a * n + i] + sb * d[(size_t) b * n + i]) / (sa + sb);
        gone[a] = true;
        size[b] += size[a];
        if (best <= height) root[find(a)] = find(b);
    }
    std::vector<int> label(n), seen(n, -1);
    int              count = 0;
    for (int i = 0; i < n; i++) {
        const int r = find(i);
        if (seen[r] < 0) seen[r] = count++;
        label[i] = seen[r];
    }
    return label;
}

// which column goes to which row so the sum gets as big as it can, -1 for rows left over
inline std::vector<int> best_pairs(const std::vector<double> & gain, int rows, int cols) {
    const bool flip = rows > cols;
    const int  n = flip ? cols : rows, m = flip ? rows : cols;
    auto       cost = [&](int i, int j) { return flip ? -gain[(size_t) j * cols + i] : -gain[(size_t) i * cols + j]; };
    const double        big = std::numeric_limits<double>::infinity();
    std::vector<double> u(n + 1, 0.0), v(m + 1, 0.0);
    std::vector<int>    owner(m + 1, 0), way(m + 1, 0);
    for (int i = 1; i <= n; i++) {
        owner[0] = i;
        int                 at = 0;
        std::vector<double> low(m + 1, big);
        std::vector<bool>   used(m + 1, false);
        do {
            used[at]     = true;
            const int row = owner[at];
            int       next = 0;
            double    delta = big;
            for (int j = 1; j <= m; j++) {
                if (used[j]) continue;
                const double c = cost(row - 1, j - 1) - u[row] - v[j];
                if (c < low[j]) {
                    low[j] = c;
                    way[j] = at;
                }
                if (low[j] < delta) {
                    delta = low[j];
                    next  = j;
                }
            }
            for (int j = 0; j <= m; j++) {
                if (used[j]) {
                    u[owner[j]] += delta;
                    v[j] -= delta;
                } else {
                    low[j] -= delta;
                }
            }
            at = next;
        } while (owner[at] != 0);
        do {
            const int before = way[at];
            owner[at]        = owner[before];
            at               = before;
        } while (at);
    }
    std::vector<int> out(rows, -1);
    for (int j = 1; j <= m; j++) {
        if (!owner[j]) continue;
        if (flip) out[j - 1] = owner[j] - 1;
        else out[owner[j] - 1] = j - 1;
    }
    return out;
}

// rows of doubles
struct Rows {
    int                 count = 0, wide = 0;
    std::vector<double> v;

    Rows() = default;
    Rows(int n, int w) : count(n), wide(w), v((size_t) n * w, 0.0) {}

    double *       operator[](int i) { return v.data() + (size_t) i * wide; }
    const double * operator[](int i) const { return v.data() + (size_t) i * wide; }

    double dot(int i, const double * other) const {
        const double * a = (*this)[i];
        double         s = 0;
        for (int k = 0; k < wide; k++) s += a[k] * other[k];
        return s;
    }

    void unit(int i) {
        double *     a = (*this)[i];
        const double n = std::max(std::sqrt(dot(i, a)), 1e-9);
        for (int k = 0; k < wide; k++) a[k] /= n;
    }

    void add(int i, const double * other) {
        double * a = (*this)[i];
        for (int k = 0; k < wide; k++) a[k] += other[k];
    }

    void divide(int i, double by) {
        double * a = (*this)[i];
        for (int k = 0; k < wide; k++) a[k] /= by;
    }
};

// merges the closest groups until none are closer than `height`, a group's distance to another is the mean over their members
inline std::vector<int> merge_groups(Rows a, Rows b, double weight, std::vector<double> size, double height) {
    const int        M = (int) size.size(), most = 600;
    const double     big = std::numeric_limits<double>::infinity();
    std::vector<int> label(M);
    std::iota(label.begin(), label.end(), 0);
    if (M < 2) return label;
    std::vector<bool>   alive(M, true), shut(M, false);
    std::vector<double> d((size_t) M * M, big);
    if (M > most) {
        std::vector<int> order(M);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return size[x] > size[y]; });
        for (int i = most; i < M; i++) shut[order[i]] = true;
    }
    auto apart = [&](int i, int j) { return 1 - a.dot(i, a[j]) + weight * (1 - b.dot(i, b[j])); };
    for (int i = 0; i < M; i++)
        for (int j = 0; j < i; j++)
            if (!shut[i] && !shut[j]) d[(size_t) i * M + j] = d[(size_t) j * M + i] = apart(i, j);
    std::vector<int> near(M);
    auto             look = [&](int i) { near[i] = (int) (std::min_element(d.begin() + (size_t) i * M, d.begin() + (size_t) (i + 1) * M) - (d.begin() + (size_t) i * M)); };
    for (int i = 0; i < M; i++) look(i);
    for (;;) {
        int i = 0;
        for (int k = 1; k < M; k++)
            if (d[(size_t) k * M + near[k]] < d[(size_t) i * M + near[i]]) i = k;
        const int    j = near[i];
        const double best = d[(size_t) i * M + j];
        if (!std::isfinite(best) || best > height) break;
        for (Rows * r : { &a, &b })
            for (int k = 0; k < r->wide; k++) (*r)[i][k] = (size[i] * (*r)[i][k] + size[j] * (*r)[j][k]) / (size[i] + size[j]);
        size[i] += size[j];
        alive[j] = false;
        for (int & l : label)
            if (l == j) l = i;
        for (int k = 0; k < M; k++) {
            d[(size_t) j * M + k] = d[(size_t) k * M + j] = big;
            const double v = !alive[k] || k == i ? big : apart(k, i);
            d[(size_t) i * M + k] = d[(size_t) k * M + i] = v;
        }
        for (int k = 0; k < M; k++) {
            if (!alive[k]) continue;
            if (k == i || near[k] == i || near[k] == j) look(k);
            else if (d[(size_t) k * M + i] < d[(size_t) k * M + near[k]]) near[k] = i;
        }
        near[j] = 0;
    }
    return label;
}

}  // namespace runo::midi
