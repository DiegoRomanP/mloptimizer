// 4d. Histogram-based random forest classifier.
//
// Features arrive pre-binned (uint8 codes, see mloptimizer/domain/model/hist_forest.py), so
// finding a split is one pass that fills a (bins x classes) histogram per candidate feature
// and a scan over the bins, instead of sorting the samples at every node.
//
// Parallelism: one OpenMP task unit per tree (schedule dynamic, trees differ in size).
// Tree t draws from CounterRng(seed, t, 0), so the forest is identical for any thread count.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "rng.hpp"

namespace py = pybind11;
using mlopt::CounterRng;

namespace {

template <typename T>
using carray = py::array_t<T, py::array::c_style | py::array::forcecast>;

struct Node {
    int32_t feature;  // -1 = hoja
    int32_t threshold;  // a la izquierda si code <= threshold
    int32_t left, right;
};

struct Tree {
    std::vector<Node> nodes;
    std::vector<double> values;  // n_nodes x n_classes, probabilidades
};

struct FitParams {
    int64_t n, p, k, n_total;
    int max_depth, min_samples_leaf, max_features;
    double min_impurity_decrease;
};

double gini_impurity(const int64_t* counts, int64_t k, int64_t total) {
    if (total == 0) return 0.0;
    double s = 0.0;
    for (int64_t c = 0; c < k; ++c) {
        double f = static_cast<double>(counts[c]) / static_cast<double>(total);
        s += f * f;
    }
    return 1.0 - s;
}

class Builder {
   public:
    Builder(const uint8_t* X, const int32_t* y, const int32_t* n_bins, const FitParams& prm, CounterRng& rng)
        : X_(X), y_(y), n_bins_(n_bins), prm_(prm), rng_(rng), features_(prm.p) {
        for (int64_t f = 0; f < prm.p; ++f) features_[f] = static_cast<int32_t>(f);
        int max_bins = *std::max_element(n_bins, n_bins + prm.p);
        hist_.resize(static_cast<size_t>(max_bins) * prm.k);
    }

    int32_t build(std::vector<int64_t>& idx, int64_t lo, int64_t hi, int depth, Tree& tree) {
        const int64_t k = prm_.k, count = hi - lo;
        std::vector<int64_t> counts(k, 0);
        for (int64_t i = lo; i < hi; ++i) ++counts[y_[idx[i]]];
        const auto id = static_cast<int32_t>(tree.nodes.size());
        tree.nodes.push_back({-1, 0, -1, -1});
        for (int64_t c = 0; c < k; ++c) tree.values.push_back(static_cast<double>(counts[c]) / count);

        const double parent = gini_impurity(counts.data(), k, count);
        if (parent == 0.0 || (prm_.max_depth > 0 && depth >= prm_.max_depth) || count < 2 * prm_.min_samples_leaf)
            return id;

        // Mejor división entre max_features features elegidas al azar (Fisher-Yates parcial)
        double best_gain = 0.0;
        int32_t best_f = -1, best_thr = 0;
        std::vector<int64_t> left(k);
        for (int m = 0; m < prm_.max_features; ++m) {
            int64_t j = m + rng_.below(prm_.p - m);
            std::swap(features_[m], features_[j]);
            const int32_t f = features_[m];
            const int32_t bins = n_bins_[f];
            if (bins < 2) continue;
            std::fill_n(hist_.begin(), static_cast<size_t>(bins) * k, 0);
            for (int64_t i = lo; i < hi; ++i) {
                int64_t s = idx[i];
                ++hist_[static_cast<size_t>(X_[s * prm_.p + f]) * k + y_[s]];
            }
            std::fill(left.begin(), left.end(), 0);
            int64_t n_left = 0;
            for (int32_t b = 0; b + 1 < bins; ++b) {
                for (int64_t c = 0; c < k; ++c) left[c] += hist_[static_cast<size_t>(b) * k + c];
                n_left = std::accumulate(left.begin(), left.end(), int64_t{0});
                const int64_t n_right = count - n_left;
                if (n_left < prm_.min_samples_leaf || n_right < prm_.min_samples_leaf) continue;
                double right_sq = 0.0, left_sq = 0.0;
                for (int64_t c = 0; c < k; ++c) {
                    double l = static_cast<double>(left[c]), r = static_cast<double>(counts[c] - left[c]);
                    left_sq += l * l;
                    right_sq += r * r;
                }
                // impureza ponderada de los hijos: sum_h (n_h/n) * (1 - sum_c (n_hc/n_h)^2)
                double children = 1.0 - (left_sq / n_left + right_sq / n_right) / count;
                double gain = parent - children;
                if (gain > best_gain + 1e-12) best_gain = gain, best_f = f, best_thr = b;
            }
        }
        // Igual que sklearn: N_t / N * (impureza - impureza ponderada de los hijos)
        if (best_f < 0 || static_cast<double>(count) / prm_.n_total * best_gain < prm_.min_impurity_decrease)
            return id;

        auto mid = std::partition(idx.begin() + lo, idx.begin() + hi,
                                  [&](int64_t s) { return X_[s * prm_.p + best_f] <= best_thr; }) - idx.begin();
        int32_t l = build(idx, lo, mid, depth + 1, tree);
        int32_t r = build(idx, mid, hi, depth + 1, tree);
        tree.nodes[id] = {best_f, best_thr, l, r};
        return id;
    }

   private:
    const uint8_t* X_;
    const int32_t* y_;
    const int32_t* n_bins_;
    const FitParams& prm_;
    CounterRng& rng_;
    std::vector<int32_t> features_;
    std::vector<int64_t> hist_;
};

int resolve(int n_threads) {
#ifdef _OPENMP
    return n_threads > 0 ? n_threads : omp_get_max_threads();
#else
    (void)n_threads;
    return 1;
#endif
}

void check_forest_args(const carray<uint8_t>& X, const carray<int32_t>& y, const carray<int32_t>& n_bins,
                       int n_classes, int n_trees, int min_samples_leaf, int max_features) {
    if (X.ndim() != 2) throw std::invalid_argument("X must be 2-D (n x p) uint8 codes");
    const int64_t n = X.shape(0), p = X.shape(1);
    if (y.size() != n || n_bins.size() != p || n == 0 || p == 0)
        throw std::invalid_argument("y needs n labels and n_bins p values (n, p >= 1)");
    if (n_classes < 1 || n_trees < 1 || min_samples_leaf < 1 || max_features < 1 || max_features > p)
        throw std::invalid_argument("invalid forest parameters");
    const int32_t* Y = y.data();
    for (int64_t i = 0; i < n; ++i)
        if (Y[i] < 0 || Y[i] >= n_classes) throw std::invalid_argument("labels must be encoded as 0..n_classes-1");
}

py::tuple forest_fit(carray<uint8_t> X, carray<int32_t> y, carray<int32_t> n_bins, int n_classes, int n_trees,
                     int max_depth, int min_samples_leaf, int max_features, double max_samples,
                     double min_impurity_decrease, bool bootstrap, uint64_t seed, int n_threads) {
    check_forest_args(X, y, n_bins, n_classes, n_trees, min_samples_leaf, max_features);
    const int64_t n = X.shape(0), p = X.shape(1);
    const int32_t* Y = y.data();
    const int64_t n_draw = bootstrap ? std::max<int64_t>(1, static_cast<int64_t>(std::llround(max_samples * n))) : n;
    const FitParams prm{n, p, n_classes, n, max_depth, min_samples_leaf, max_features, min_impurity_decrease};
    const uint8_t* Xp = X.data();
    const int32_t* B = n_bins.data();
    std::vector<Tree> trees(n_trees);
    const int threads = resolve(n_threads);
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic) num_threads(threads)
        for (int t = 0; t < n_trees; ++t) {
            CounterRng rng(seed, static_cast<uint64_t>(t), 0);
            std::vector<int64_t> idx(n_draw);
            for (int64_t i = 0; i < n_draw; ++i) idx[i] = bootstrap ? rng.below(n) : i;
            Builder(Xp, Y, B, prm, rng).build(idx, 0, n_draw, 0, trees[t]);
        }
    }
    // Se aplanan los árboles en arrays contiguos; roots[t] es el nodo raíz del árbol t
    int64_t total = 0;
    for (auto& tr : trees) total += static_cast<int64_t>(tr.nodes.size());
    carray<int32_t> nodes({total, int64_t{4}});
    carray<double> values({total, static_cast<int64_t>(n_classes)});
    carray<int32_t> roots(n_trees);
    int32_t* N = nodes.mutable_data();
    double* V = values.mutable_data();
    int64_t off = 0;
    for (int t = 0; t < n_trees; ++t) {
        roots.mutable_data()[t] = static_cast<int32_t>(off);
        for (auto& nd : trees[t].nodes) {
            const int32_t shift = static_cast<int32_t>(off);
            int32_t* row = N + 4 * (off + (&nd - trees[t].nodes.data()));
            row[0] = nd.feature;
            row[1] = nd.threshold;
            row[2] = nd.left < 0 ? -1 : nd.left + shift;
            row[3] = nd.right < 0 ? -1 : nd.right + shift;
        }
        std::copy(trees[t].values.begin(), trees[t].values.end(), V + off * n_classes);
        off += static_cast<int64_t>(trees[t].nodes.size());
    }
    return py::make_tuple(nodes, values, roots);
}

carray<double> forest_predict_proba(carray<uint8_t> X, carray<int32_t> nodes, carray<double> values,
                                    carray<int32_t> roots, int n_threads) {
    if (X.ndim() != 2 || nodes.ndim() != 2 || nodes.shape(1) != 4 || values.ndim() != 2)
        throw std::invalid_argument("bad forest arrays");
    const int64_t n = X.shape(0), p = X.shape(1), k = values.shape(1), n_trees = roots.size();
    carray<double> out({n, k});
    const uint8_t* Xp = X.data();
    const int32_t* N = nodes.data();
    const double* V = values.data();
    const int32_t* R = roots.data();
    double* O = out.mutable_data();
    const int threads = resolve(n_threads);
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(threads)
        for (int64_t i = 0; i < n; ++i) {
            double* o = O + i * k;
            std::fill_n(o, k, 0.0);
            for (int64_t t = 0; t < n_trees; ++t) {
                int32_t node = R[t];
                while (N[4 * node] >= 0) {
                    const int32_t* nd = N + 4 * node;
                    node = Xp[i * p + nd[0]] <= nd[1] ? nd[2] : nd[3];
                }
                for (int64_t c = 0; c < k; ++c) o[c] += V[node * k + c];
            }
            for (int64_t c = 0; c < k; ++c) o[c] /= static_cast<double>(n_trees);
        }
    }
    return out;
}

// K-fold CV in one call: the k * n_trees trees (fold f trains on the rows whose fold id is
// not f) are built in a single OpenMP region, then every row is predicted by the trees of
// its own fold. Tree t of fold f draws from CounterRng(seed, t, f), so fold 0 matches
// forest_fit on its training rows, and the result does not depend on n_threads.
carray<int32_t> forest_cv(carray<uint8_t> X, carray<int32_t> y, carray<int32_t> fold, int n_folds,
                          carray<int32_t> n_bins, int n_classes, int n_trees, int max_depth, int min_samples_leaf,
                          int max_features, double max_samples, double min_impurity_decrease, bool bootstrap,
                          uint64_t seed, int n_threads) {
    check_forest_args(X, y, n_bins, n_classes, n_trees, min_samples_leaf, max_features);
    const int64_t n = X.shape(0), p = X.shape(1);
    if (fold.size() != n || n_folds < 2) throw std::invalid_argument("fold needs n ids and n_folds >= 2");
    const int32_t* Fd = fold.data();
    std::vector<std::vector<int64_t>> train(n_folds);
    for (int64_t i = 0; i < n; ++i) {
        if (Fd[i] < 0 || Fd[i] >= n_folds) throw std::invalid_argument("fold ids must be in 0..n_folds-1");
        for (int f = 0; f < n_folds; ++f)
            if (f != Fd[i]) train[f].push_back(i);
    }
    for (auto& tr : train)
        if (tr.empty()) throw std::invalid_argument("every fold needs training rows");

    const uint8_t* Xp = X.data();
    const int32_t* Y = y.data();
    const int32_t* B = n_bins.data();
    const int64_t tasks = static_cast<int64_t>(n_folds) * n_trees;
    std::vector<Tree> trees(tasks);  // trees[f * n_trees + t]
    carray<int32_t> out(n);
    int32_t* O = out.mutable_data();
    const int threads = resolve(n_threads);
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic) num_threads(threads)
        for (int64_t task = 0; task < tasks; ++task) {
            const int f = static_cast<int>(task / n_trees), t = static_cast<int>(task % n_trees);
            const std::vector<int64_t>& rows = train[f];
            const int64_t m = static_cast<int64_t>(rows.size());
            const int64_t n_draw =
                bootstrap ? std::max<int64_t>(1, static_cast<int64_t>(std::llround(max_samples * m))) : m;
            const FitParams prm{m, p, n_classes, m, max_depth, min_samples_leaf, max_features, min_impurity_decrease};
            CounterRng rng(seed, static_cast<uint64_t>(t), static_cast<uint64_t>(f));
            std::vector<int64_t> idx(n_draw);
            for (int64_t i = 0; i < n_draw; ++i) idx[i] = rows[bootstrap ? rng.below(m) : i];
            Builder(Xp, Y, B, prm, rng).build(idx, 0, n_draw, 0, trees[task]);
        }
#pragma omp parallel num_threads(threads)
        {
            std::vector<double> proba(n_classes);
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; ++i) {
                std::fill(proba.begin(), proba.end(), 0.0);
                for (int t = 0; t < n_trees; ++t) {
                    const Tree& tr = trees[static_cast<int64_t>(Fd[i]) * n_trees + t];
                    int32_t node = 0;
                    while (tr.nodes[node].feature >= 0) {
                        const Node& nd = tr.nodes[node];
                        node = Xp[i * p + nd.feature] <= nd.threshold ? nd.left : nd.right;
                    }
                    for (int c = 0; c < n_classes; ++c) proba[c] += tr.values[node * n_classes + c];
                }
                // Primer máximo, como argmax de numpy sobre predict_proba
                O[i] = static_cast<int32_t>(std::max_element(proba.begin(), proba.end()) - proba.begin());
            }
        }
    }
    return out;
}

}  // namespace

void register_forest(py::module_& m) {
    m.def("forest_fit", &forest_fit, py::arg("X"), py::arg("y"), py::arg("n_bins"), py::arg("n_classes"),
          py::arg("n_trees"), py::arg("max_depth"), py::arg("min_samples_leaf"), py::arg("max_features"),
          py::arg("max_samples"), py::arg("min_impurity_decrease"), py::arg("bootstrap"), py::arg("seed"),
          py::arg("n_threads") = 0,
          "Fit a histogram random forest on uint8 codes; returns (nodes[n x 4], values[n x k], roots).");
    m.def("forest_predict_proba", &forest_predict_proba, py::arg("X"), py::arg("nodes"), py::arg("values"),
          py::arg("roots"), py::arg("n_threads") = 0);
    m.def("forest_cv", &forest_cv, py::arg("X"), py::arg("y"), py::arg("fold"), py::arg("n_folds"),
          py::arg("n_bins"), py::arg("n_classes"), py::arg("n_trees"), py::arg("max_depth"),
          py::arg("min_samples_leaf"), py::arg("max_features"), py::arg("max_samples"),
          py::arg("min_impurity_decrease"), py::arg("bootstrap"), py::arg("seed"), py::arg("n_threads") = 0,
          "K-fold CV of the histogram forest; returns the out-of-fold class index of every row.");
}
