#include <algorithm>
#include <cmath>
#include <memory>
#include <string>

#include "Runner.hpp"

static double logisticSurvival(double x, double mu, double s) {
    double z = (x - mu) / s;
    if (z > 50.0) return 0.0;
    if (z < -50.0) return 1.0;
    return 1.0 / (1.0 + std::exp(z));
}

class StepwiseLambda final : public Environment::LambdaModel {
public:
    double value(double price, int q, double sc) const override {
        double qq = std::max(q, 0);

        const double h1 = 0.01;
        const double h2 = 0.05;
        const double q0 = 8.0;

        double h = price + h1 * qq + h2 * std::max(qq - q0, 0.0);
        return 4.0 * logisticSurvival(h, 1.4, 0.7);
    }
};   

int main() {
    auto model = std::make_shared<StepwiseLambda>();

    Environment::Params params = Environment::defaultParams();
    params.numServers = 1;
    params.mu = 1.25;
    params.totalLen = 200;
    params.sc = 0.01;

    runSimulationToCsv(
        100,
        200,
        10000000.0,
        true,
        "data_stepwise",
        params,
        model
    );

    return 0;
}