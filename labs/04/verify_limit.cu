// Avoid formatting 100 million doubles when checking the exact inverse at n=10000.
#define main submission_main
#include "main.cu"
#undef main
#include <algorithm>

int main() {
    try {
        constexpr int n = 10000;
        std::vector<double> matrix(size_t(2) * n * n);
        for (int i = 0; i < n; ++i) {
            matrix[size_t(i) * n + i] = i % 7 + 1;
            matrix[size_t(n + i) * n + i] = 1;
        }
        double ms = invert(matrix, n, 128, 128);
        double error = 0;
        for (int c = 0; c < n; ++c) {
            for (int r = 0; r < n; ++r) {
                double actual = matrix[size_t(n + c) * n + r];
                if (!std::isfinite(actual)) throw std::runtime_error("nonfinite result");
                double expected = r == c ? 1.0 / (r % 7 + 1) : 0.0;
                error = std::max(error, std::abs(actual - expected));
            }
        }
        std::printf("n=%d ms=%.6f max_abs_error=%.17g\n", n, ms, error);
        return error > 1e-10;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
