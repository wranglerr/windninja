#pragma once

// Local research interchange format: little-endian int32 / IEEE binary64.
// Upper-triangular symmetric CSR, diagonal first. Never used in normal builds.
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace solver_research {
static_assert(sizeof(int) == 4 && sizeof(double) == 8);
static_assert(std::numeric_limits<double>::is_iec559);
static_assert(std::endian::native == std::endian::little);
constexpr char magic[8] = {'W','N','S','O','L','V','0','1'};

template<class T> void write(std::ostream& out, const T* p, size_t n = 1) {
    out.write(reinterpret_cast<const char*>(p), sizeof(T) * n);
    if (!out) throw std::runtime_error("Cannot write solver fixture");
}
template<class T> void read(std::istream& in, T* p, size_t n = 1) {
    in.read(reinterpret_cast<char*>(p), sizeof(T) * n);
    if (!in) throw std::runtime_error("Truncated solver fixture");
}

inline void capture(const char* path, int n, const int* rows, const int* cols,
                    const double* a, const double* b, const double* x,
                    int maxits, int print_iters, double tol) {
    // Refuse multi-solve/point-matching capture into a single fixture.
    if (std::filesystem::exists(path))
        throw std::runtime_error("Solver capture path already exists");
    std::ofstream out(path, std::ios::binary);
    const int nnz = rows[n];
    write(out, magic, 8);
    for (int value : {n, nnz, maxits, print_iters}) write(out, &value);
    write(out, &tol);
    write(out, rows, n + 1); write(out, cols, nnz);
    write(out, a, nnz); write(out, b, n); write(out, x, n);
}

struct Fixture {
    int n, nnz, maxits, print_iters;
    double tol;
    std::vector<int> rows, cols;
    std::vector<double> a, b, x;
    explicit Fixture(const char* path) {
        std::ifstream in(path, std::ios::binary);
        char signature[8]; read(in, signature, 8);
        if (!std::equal(signature, signature + 8, magic))
            throw std::runtime_error("Invalid fixture signature");
        read(in, &n); read(in, &nnz); read(in, &maxits); read(in, &print_iters); read(in, &tol);
        if (n <= 0 || nnz < n || maxits <= 0 || print_iters <= 0 ||
            !std::isfinite(tol) || tol <= 0 || tol >= 1)
            throw std::runtime_error("Invalid fixture dimensions or tolerance");
        const uint64_t bytes = 32ULL + 4ULL * (uint64_t(n) + 1) +
                               12ULL * nnz + 16ULL * n;
        if (std::filesystem::file_size(path) != bytes)
            throw std::runtime_error("Fixture size mismatch");
        rows.resize(size_t(n) + 1); cols.resize(nnz);
        a.resize(nnz); b.resize(n); x.resize(n);
        read(in, rows.data(), rows.size()); read(in, cols.data(), cols.size());
        read(in, a.data(), a.size()); read(in, b.data(), b.size()); read(in, x.data(), x.size());
        if (rows[0] != 0 || rows[n] != nnz)
            throw std::runtime_error("Invalid CSR offsets");
        for (int i = 0; i < n; ++i) {
            if (rows[i] < 0 || rows[i] >= rows[i+1] || rows[i+1] > nnz ||
                cols[rows[i]] != i || a[rows[i]] <= 0)
                throw std::runtime_error("Invalid CSR row/diagonal");
            int previous = i - 1;
            for (int j = rows[i]; j < rows[i+1]; ++j) {
                if (cols[j] <= previous || cols[j] >= n || !std::isfinite(a[j]))
                    throw std::runtime_error("Invalid CSR column/value");
                previous = cols[j];
            }
            if (!std::isfinite(b[i]) || !std::isfinite(x[i]))
                throw std::runtime_error("Nonfinite fixture vector");
        }
    }

    // Independent, serial, extended-precision residual; never call candidate SpMV.
    double residual(const std::vector<double>& solution) const {
        std::vector<long double> ax(n, 0);
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(solution[i])) return std::numeric_limits<double>::infinity();
            for (int j = rows[i]; j < rows[i+1]; ++j) {
                ax[i] += (long double)a[j] * solution[cols[j]];
                if (cols[j] != i) ax[cols[j]] += (long double)a[j] * solution[i];
            }
        }
        long double rr = 0, bb = 0;
        for (int i = 0; i < n; ++i) {
            const long double r = (long double)b[i] - ax[i];
            rr += r*r; bb += (long double)b[i]*b[i];
        }
        return double(std::sqrt(rr / (bb > 0 ? bb : 1)));
    }
};
}
