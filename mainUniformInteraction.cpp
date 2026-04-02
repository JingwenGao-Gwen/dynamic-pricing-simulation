#include <algorithm>
#include <cmath>
#include <memory>
#include <string>

#include "Runner.hpp"

// =========================
// 1) Uniform survival
// =========================
static double unifSurvival(double x, double a, double b) {
    if (x <= a) return 1.0;
    if (x >= b) return 0.0;
    return (b - x) / (b - a);
}

// =========================
// 2) Sigmoid helper
// =========================
static double sigmoid(double x) {
    if (x > 50.0) return 1.0;
    if (x < -50.0) return 0.0;
    return 1.0 / (1.0 + std::exp(-x));
}

// =========================
// Case A: Interaction-Jump
// =========================
class UniformJumpLambda final : public Environment::LambdaModel {
public:
    double value(double price, int q, double sc) const override {
        double qq = std::max(q, 0);

        // parameters (和你python一致)
        const double a = 0.08;
        const double Delta = 0.40;
        const double q0 = 6.0;
        const double p_l = 1.25;

        double h = price + a * qq;
        if (qq >= q0) {
            h += Delta * (price - p_l);
        }

        return 4.0 * unifSurvival(h, 0.0, 3.6);
    }
};

// =========================
// Case B: Interaction-Sigmoid
// =========================
class UniformSigmoidLambda final : public Environment::LambdaModel {
public:
    double value(double price, int q, double sc) const override {
        double qq = std::max(q, 0);

        const double a = 0.08;
        const double Delta = 0.45;
        const double q0 = 6.0;
        const double s = 1.5;
        const double p_l = 1.25;

        double h = price + a * qq
                 + Delta * (price - p_l) * sigmoid((qq - q0) / s);

        return 4.0 * unifSurvival(h, 0.0, 3.6);
    }
};

// =========================
// 3) main (跑两个case)
// =========================
int main() {

    Environment::Params params = Environment::defaultParams();
    params.numServers = 1;
    params.mu = 1.25;
    params.totalLen = 200;
    params.sc = 0.01;

    // ---------- Case A ----------
    {
        auto model = std::make_shared<UniformJumpLambda>();

        runSimulationToCsv(
            100,
            200,
            10000000.0,
            true,
            "data_uniform_jump",
            params,
            model
        );
    }

    // ---------- Case B ----------
    {
        auto model = std::make_shared<UniformSigmoidLambda>();

        runSimulationToCsv(
            100,
            200,
            10000000.0,
            true,
            "data_uniform_sigmoid",
            params,
            model
        );
    }

    return 0;
}