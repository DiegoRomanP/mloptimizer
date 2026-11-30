// mloptimizer._native._core: GA operators, metrics, a kNN surrogate and (forest.cpp) a
// histogram random forest, with OpenMP.
//
// Arrays cross the boundary without copies (C-contiguous numpy buffers). Every function
// releases the GIL while it computes, so other Python threads can run meanwhile.
// mloptimizer/_native/_fallback.py is the pure-Python reference of each function.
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

template <typename T>
using carray = py::array_t<T, py::array::c_style | py::array::forcecast>;

namespace {

int max_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

int resolve_threads(int n_threads) { return n_threads > 0 ? n_threads : max_threads(); }

// ---------------------------------------------------------------------------------------
// 4a. Generational GA step: elitism + tournament + two-point crossover + Gaussian mutation
// ---------------------------------------------------------------------------------------

struct GaParams {
    int tournsize;
    double cxpb, mutpb, indpb, sigma;
};

int64_t tournament(CounterRng& rng, const double* score, int64_t n, int tournsize) {
    int64_t best = -1;
    for (int t = 0; t < tournsize; ++t) {
        int64_t i = rng.below(n);
        if (best < 0 || score[i] > score[best]) best = i;
    }
    return best;
}

void mutate(CounterRng& rng, int32_t* c, const int32_t* low, const int32_t* high, int64_t d, const GaParams& p) {
    if (!(rng.uniform() < p.mutpb)) return;
    for (int64_t g = 0; g < d; ++g) {
        if (!(rng.uniform() < p.indpb)) continue;
        int64_t span = static_cast<int64_t>(high[g]) - low[g];
        if (span <= 0) continue;
        auto delta = static_cast<int64_t>(std::nearbyint(rng.normal() * p.sigma * static_cast<double>(span)));
        if (delta == 0) delta = rng.uniform() < 0.5 ? -1 : 1;
        c[g] = static_cast<int32_t>(std::clamp<int64_t>(c[g] + delta, low[g], high[g]));
    }
}

carray<int32_t> ga_next(carray<int32_t> pop, carray<double> score, carray<int32_t> low, carray<int32_t> high,
                        int n_elites, int tournsize, double cxpb, double mutpb, double indpb, double sigma,
                        uint64_t seed, uint64_t gen, int n_threads) {
    if (pop.ndim() != 2) throw std::invalid_argument("pop must be a 2-D array (N x d)");
    const int64_t n = pop.shape(0), d = pop.shape(1);
    if (score.size() != n || low.size() != d || high.size() != d)
        throw std::invalid_argument("score must have N values and low/high d values");
    if (n < 1 || n_elites < 0 || n_elites > n || tournsize < 1)
        throw std::invalid_argument("need N >= 1, 0 <= n_elites <= N and tournsize >= 1");
    const GaParams p{tournsize, cxpb, mutpb, indpb, sigma};

    carray<int32_t> out({n, d});
    const int32_t* P = pop.data();
    const double* S = score.data();
    const int32_t* L = low.data();
    const int32_t* H = high.data();
    int32_t* O = out.mutable_data();
    const int threads = resolve_threads(n_threads);
    {
        py::gil_scoped_release release;
        // Elitismo: los n_elites mejores, orden estable (como sorted() en Python)
        std::vector<int64_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [S](int64_t a, int64_t b) { return S[a] > S[b]; });
        for (int64_t e = 0; e < n_elites; ++e) std::copy_n(P + order[e] * d, d, O + e * d);

        const int64_t n_children = n - n_elites;
        const int64_t pairs = (n_children + 1) / 2;
        // Cada pareja escribe filas distintas de O: sin carreras ni secciones críticas
#pragma omp parallel for schedule(static) num_threads(threads)
        for (int64_t k = 0; k < pairs; ++k) {
            CounterRng rng(seed, gen, static_cast<uint64_t>(k));
            const int32_t* a = P + tournament(rng, S, n, p.tournsize) * d;
            const int32_t* b = P + tournament(rng, S, n, p.tournsize) * d;
            std::vector<int32_t> c1(a, a + d), c2(b, b + d);
            if (rng.uniform() < p.cxpb && d > 1) {
                int64_t i = rng.below(d + 1), j = rng.below(d + 1);
                if (i > j) std::swap(i, j);
                for (int64_t g = i; g < j; ++g) std::swap(c1[g], c2[g]);
            }
            mutate(rng, c1.data(), L, H, d, p);
            mutate(rng, c2.data(), L, H, d, p);
            const int64_t row = n_elites + 2 * k;
            std::copy_n(c1.data(), d, O + row * d);
            if (row + 1 < n) std::copy_n(c2.data(), d, O + (row + 1) * d);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------
// 4a. Differential Evolution rand/1/bin trials in the normalized space [0, 1]^d
// ---------------------------------------------------------------------------------------

carray<double> de_next(carray<double> pop, double F, double CR, int64_t n_trials, uint64_t seed, uint64_t gen,
                       int n_threads) {
    if (pop.ndim() != 2) throw std::invalid_argument("pop must be a 2-D array (N x d)");
    const int64_t n = pop.shape(0), d = pop.shape(1);
    if (n < 1 || d < 1 || n_trials < 0 || !(CR >= 0.0 && CR <= 1.0))
        throw std::invalid_argument("need N >= 1, d >= 1, n_trials >= 0 and 0 <= CR <= 1");
    carray<double> out({n_trials, d});
    const double* P = pop.data();
    double* O = out.mutable_data();
    const int threads = resolve_threads(n_threads);
    {
        py::gil_scoped_release release;
        // Cada trial escribe su propia fila y tiene su propio flujo (seed, gen, k)
#pragma omp parallel for schedule(static) num_threads(threads)
        for (int64_t k = 0; k < n_trials; ++k) {
            CounterRng rng(seed, gen, static_cast<uint64_t>(k));
            const int64_t i = k % n;
            int64_t r[3];
            for (int j = 0; j < 3; ++j) {
                // Distintos entre sí y del objetivo cuando hay al menos 4 individuos
                bool clash;
                do {
                    r[j] = rng.below(n);
                    clash = n >= 4 && (r[j] == i || (j > 0 && r[j] == r[0]) || (j > 1 && r[j] == r[1]));
                } while (clash);
            }
            const double* a = P + r[0] * d;
            const double* b = P + r[1] * d;
            const double* c = P + r[2] * d;
            const double* x = P + i * d;
            const int64_t jrand = rng.below(d);
            for (int64_t g = 0; g < d; ++g) {
                const bool take = rng.uniform() < CR || g == jrand;
                const double m = a[g] + F * (b[g] - c[g]);
                O[k * d + g] = take ? std::clamp(m, 0.0, 1.0) : x[g];
            }
        }
    }
    return out;
}

// Fitness sintético para medir el motor sin entrenar modelos (Rastrigin con signo cambiado).
carray<double> rastrigin(carray<int32_t> pop, double scale, int n_threads) {
    if (pop.ndim() != 2) throw std::invalid_argument("pop must be a 2-D array (N x d)");
    const int64_t n = pop.shape(0), d = pop.shape(1);
    carray<double> out(n);
    const int32_t* P = pop.data();
    double* O = out.mutable_data();
    const int threads = resolve_threads(n_threads);
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(threads)
        for (int64_t i = 0; i < n; ++i) {
            double s = 10.0 * static_cast<double>(d);
            for (int64_t g = 0; g < d; ++g) {
                double x = P[i * d + g] / scale;
                s += x * x - 10.0 * std::cos(2.0 * mlopt::PI * x);
            }
            O[i] = -s;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------
// 4b. Metrics with OpenMP reductions
// ---------------------------------------------------------------------------------------

void check_same_size(const py::array& a, const py::array& b) {
    if (a.size() != b.size()) throw std::invalid_argument("y_true and y_pred must have the same length");
    if (a.size() == 0) throw std::invalid_argument("empty input");
}

double accuracy(carray<int64_t> y_true, carray<int64_t> y_pred, int n_threads) {
    check_same_size(y_true, y_pred);
    const int64_t n = y_true.size();
    const int64_t* t = y_true.data();
    const int64_t* p = y_pred.data();
    const int threads = resolve_threads(n_threads);
    int64_t hits = 0;
    {
        py::gil_scoped_release release;
#pragma omp parallel for reduction(+ : hits) schedule(static) num_threads(threads)
        for (int64_t i = 0; i < n; ++i) hits += t[i] == p[i];
    }
    return static_cast<double>(hits) / static_cast<double>(n);
}

// Matriz de confusión sobre las etiquetas ordenadas de y_true ∪ y_pred (como sklearn).
// Cada hilo acumula en su propia matriz y al final se suman (reducción manual).
std::vector<int64_t> confusion(const int64_t* t, const int64_t* p, int64_t n, std::vector<int64_t>& labels,
                               int threads) {
    labels.assign(t, t + n);
    labels.insert(labels.end(), p, p + n);
    std::sort(labels.begin(), labels.end());
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
    const int64_t k = static_cast<int64_t>(labels.size());
    auto index = [&labels](int64_t v) {
        return std::lower_bound(labels.begin(), labels.end(), v) - labels.begin();
    };
    std::vector<int64_t> cm(k * k, 0);
#pragma omp parallel num_threads(threads)
    {
        std::vector<int64_t> local(k * k, 0);
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < n; ++i) ++local[index(t[i]) * k + index(p[i])];
#pragma omp critical
        for (int64_t j = 0; j < k * k; ++j) cm[j] += local[j];
    }
    return cm;
}

carray<int64_t> confusion_matrix(carray<int64_t> y_true, carray<int64_t> y_pred, int n_threads) {
    check_same_size(y_true, y_pred);
    std::vector<int64_t> labels, cm;
    {
        py::gil_scoped_release release;
        cm = confusion(y_true.data(), y_pred.data(), y_true.size(), labels, resolve_threads(n_threads));
    }
    const auto k = static_cast<py::ssize_t>(labels.size());
    carray<int64_t> out({k, k});
    std::copy(cm.begin(), cm.end(), out.mutable_data());
    return out;
}

double balanced_accuracy(carray<int64_t> y_true, carray<int64_t> y_pred, int n_threads) {
    check_same_size(y_true, y_pred);
    std::vector<int64_t> labels, cm;
    {
        py::gil_scoped_release release;
        cm = confusion(y_true.data(), y_pred.data(), y_true.size(), labels, resolve_threads(n_threads));
    }
    const int64_t k = static_cast<int64_t>(labels.size());
    double sum = 0.0;
    int64_t classes = 0;
    for (int64_t c = 0; c < k; ++c) {
        int64_t support = 0;
        for (int64_t j = 0; j < k; ++j) support += cm[c * k + j];
        if (support == 0) continue;  // clase solo predicha: sklearn la ignora (con un warning)
        sum += static_cast<double>(cm[c * k + c]) / static_cast<double>(support);
        ++classes;
    }
    return sum / static_cast<double>(classes);
}

// Error medio con exponente 1 (MAE) o 2 (MSE).
double mean_error(carray<double> y_true, carray<double> y_pred, int power, int n_threads) {
    check_same_size(y_true, y_pred);
    const int64_t n = y_true.size();
    const double* t = y_true.data();
    const double* p = y_pred.data();
    const int threads = resolve_threads(n_threads);
    double s = 0.0;
    {
        py::gil_scoped_release release;
#pragma omp parallel for reduction(+ : s) schedule(static) num_threads(threads)
        for (int64_t i = 0; i < n; ++i) {
            double e = t[i] - p[i];
            s += power == 1 ? std::fabs(e) : e * e;
        }
    }
    return s / static_cast<double>(n);
}

// ---------------------------------------------------------------------------------------
// 4c. kNN regression surrogate (inverse-distance weighting), parallel over queries
// ---------------------------------------------------------------------------------------

carray<double> knn_predict(carray<double> X, carray<double> y, carray<double> Q, int k, int n_threads) {
    if (X.ndim() != 2 || Q.ndim() != 2 || X.shape(1) != Q.shape(1))
        throw std::invalid_argument("X (m x d) and Q (q x d) must be 2-D with the same d");
    const int64_t m = X.shape(0), d = X.shape(1), q = Q.shape(0);
    if (y.size() != m || m == 0) throw std::invalid_argument("y must have one value per row of X (m >= 1)");
    if (k < 1) throw std::invalid_argument("k must be >= 1");
    const int64_t kk = std::min<int64_t>(k, m);
    carray<double> out(q);
    const double* Xp = X.data();
    const double* Yp = y.data();
    const double* Qp = Q.data();
    double* O = out.mutable_data();
    const int threads = resolve_threads(n_threads);
    {
        py::gil_scoped_release release;
#pragma omp parallel num_threads(threads)
        {
            std::vector<std::pair<double, int64_t>> dist(m);
#pragma omp for schedule(static)
            for (int64_t i = 0; i < q; ++i) {
                for (int64_t j = 0; j < m; ++j) {
                    double s = 0.0;
                    for (int64_t g = 0; g < d; ++g) {
                        double e = Qp[i * d + g] - Xp[j * d + g];
                        s += e * e;
                    }
                    dist[j] = {s, j};
                }
                std::partial_sort(dist.begin(), dist.begin() + kk, dist.end());
                if (dist[0].first == 0.0) {  // punto ya evaluado: su valor exacto
                    O[i] = Yp[dist[0].second];
                    continue;
                }
                double wsum = 0.0, ysum = 0.0;
                for (int64_t r = 0; r < kk; ++r) {
                    double w = 1.0 / std::sqrt(dist[r].first);
                    wsum += w;
                    ysum += w * Yp[dist[r].second];
                }
                O[i] = ysum / wsum;
            }
        }
    }
    return out;
}

}  // namespace

void register_forest(py::module_& m);  // forest.cpp

PYBIND11_MODULE(_core, m) {
    m.doc() = "Native (C++/OpenMP) kernels for mloptimizer";
    m.def("max_threads", &max_threads, "OpenMP threads used when n_threads=0 (1 without OpenMP)");
    m.def("ga_next", &ga_next, py::arg("pop"), py::arg("score"), py::arg("low"), py::arg("high"),
          py::arg("n_elites"), py::arg("tournsize"), py::arg("cxpb"), py::arg("mutpb"), py::arg("indpb"),
          py::arg("sigma"), py::arg("seed"), py::arg("gen"), py::arg("n_threads") = 0,
          "Next generation (elites + tournament, two-point crossover, Gaussian integer mutation). "
          "score is maximized. The result does not depend on n_threads.");
    m.def("de_next", &de_next, py::arg("pop"), py::arg("F"), py::arg("CR"), py::arg("n_trials"), py::arg("seed"),
          py::arg("gen"), py::arg("n_threads") = 0,
          "Differential Evolution rand/1/bin trials (trial k targets row k % N) in [0, 1]^d. "
          "The result does not depend on n_threads.");
    m.def("rastrigin",&rastrigin, py::arg("pop"), py::arg("scale") = 100.0, py::arg("n_threads") = 0);
    m.def("accuracy", &accuracy, py::arg("y_true"), py::arg("y_pred"), py::arg("n_threads") = 0);
    m.def("balanced_accuracy", &balanced_accuracy, py::arg("y_true"), py::arg("y_pred"), py::arg("n_threads") = 0);
    m.def("confusion_matrix", &confusion_matrix, py::arg("y_true"), py::arg("y_pred"), py::arg("n_threads") = 0);
    m.def("mean_error", &mean_error, py::arg("y_true"), py::arg("y_pred"), py::arg("power"), py::arg("n_threads") = 0);
    m.def("knn_predict", &knn_predict, py::arg("X"), py::arg("y"), py::arg("Q"), py::arg("k") = 5,
          py::arg("n_threads") = 0);
    register_forest(m);
}
