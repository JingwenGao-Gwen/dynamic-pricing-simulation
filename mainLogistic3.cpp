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

static double sigmoid(double x) {
    if (x > 50.0) return 1.0;
    if (x < -50.0) return 0.0;
    return 1.0 / (1.0 + std::exp(-x));
}

class SigmoidLambda final : public Environment::LambdaModel {
public:
    double value(double price, int q, double sc) const override {
        double qq = std::max(q, 0);

        // Case D: h(p,q)=p+h*q+Delta*sigmoid((q-q0)/s)
        const double h_coef = 0.01;
        const double Delta = 1.0;
        const double q0 = 8.0;
        const double s = 2.0;

        double h = price + h_coef * qq + Delta * sigmoid((qq - q0) / s);

        // Logistic utility params
        return 4.0 * logisticSurvival(h, 1.7, 0.4);
    }
};

int main() {
    auto model = std::make_shared<SigmoidLambda>();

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
        "data_sigmoid",
        params,
        model
    );

    return 0;
}