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

class NaorLambda final : public Environment::LambdaModel {
public:
    double value(double price, int q, double sc) const override {
        double qq = std::max(q, 0);

        // Case A: h(p,q) = p + a*q
        const double a = 0.01;
        double h = price + a * qq;

        // Logistic utility params: U ~ Logistic(mu=1.4, s=0.7)
        const double muU = 1.4;
        const double sU  = 0.7;

        // Lambda = 3.0
        return 3.0 * logisticSurvival(h, muU, sU);
    }
};

int main() {
    auto model = std::make_shared<NaorLambda>();

    Environment::Params params = Environment::defaultParams();
    params.numServers = 1;
    params.mu = 1.25;
    params.totalLen = 200;
    params.sc = 0.01;

    runSimulationToCsv(
        100,              // totalExperiments
        200,              // cycleNum
        10000000.0,       // totalT
        true,             // nonIncrease
        "data_naor",      // new output folder
        params,
        model
    );

    return 0;
}