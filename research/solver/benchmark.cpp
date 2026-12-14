#include "fixture.h"
#include "ninja.h"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <omp.h>

class SolverResearchAccess {
public:
    static bool solve(ninja& model, solver_research::Fixture& f,
                      std::vector<double>& x) {
        return model.solve(f.a.data(), f.b.data(), x.data(), f.rows.data(),
                           f.cols.data(), f.n, f.maxits, f.print_iters, f.tol);
    }
};

int main(int argc, char** argv) {
    try {
        if (argc != 6) throw std::runtime_error(
            "Usage: solver_bench FIXTURE THREADS REPEATS METRICS.json SOLUTION.bin");
        const int threads = std::stoi(argv[2]), repeats = std::stoi(argv[3]);
        if (threads < 1 || repeats < 1 || repeats > 1000)
            throw std::runtime_error("Invalid threads/repeats");
        omp_set_dynamic(0); omp_set_num_threads(threads);
        const solver_research::Fixture original(argv[1]);
        std::vector<double> times, residuals, first, solution;
        double max_repeat_difference = 0;
        for (int run = -1; run < repeats; ++run) {
            // Reset all inputs outside timing, including the initial guess.
            auto fixture = original;
            solution = original.x;
            ninja model;
            model.input.Com->noSolverProgress();
            const auto start = std::chrono::steady_clock::now();
            const bool ok = SolverResearchAccess::solve(model, fixture, solution);
            const auto end = std::chrono::steady_clock::now();
            const double residual = original.residual(solution);
            if (!ok || !std::isfinite(residual) || residual > original.tol * (1 + 1e-6))
                throw std::runtime_error("Independent true residual failed");
            if (run == -1) first = solution;
            for (int i = 0; i < original.n; ++i)
                max_repeat_difference = std::max(max_repeat_difference, std::abs(solution[i] - first[i]));
            if (run >= 0) {
                times.push_back(std::chrono::duration<double>(end-start).count());
                residuals.push_back(residual);
            }
        }
        std::ofstream out(argv[4]);
        out << std::setprecision(17) << "{\"n\":" << original.n
            << ",\"nnz_upper\":" << original.nnz << ",\"threads\":" << threads
            << ",\"tolerance\":" << original.tol
            << ",\"max_repeat_difference\":" << max_repeat_difference << ",\"seconds\":[";
        for (size_t i = 0; i < times.size(); ++i) out << (i ? "," : "") << times[i];
        out << "],\"true_residuals\":[";
        for (size_t i = 0; i < residuals.size(); ++i) out << (i ? "," : "") << residuals[i];
        out << "]}\n";
        if (!out) throw std::runtime_error("Cannot write metrics");
        std::ofstream binary(argv[5], std::ios::binary);
        solver_research::write(binary, solution.data(), solution.size());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
