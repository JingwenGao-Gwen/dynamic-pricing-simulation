#include <algorithm>
#include <cmath>
#include <memory>
#include <string>

#include "Runner.hpp"

static double expSurvival(double x, double lambda_u) {
    if (x <= 0.0) return 1.0;
    double y = -lambda_u * x;
    if (y < -700.0) return 0.0;
    return std::exp(y);
}

class ExpSmallQPiecewiseLambda final : public Environment::LambdaModel {
public:
    double value(double price, int q, double sc) const override {
        double qq = std::max(q, 0);

        // Global params from python
        const double Lambda = 3.0;
        const double lambda_u = 0.35;

        // Case B: h = p + gamma*p*1(q>q0) + a*q
        const double gamma = 1.8;
        const double q0 = 6.0;
        const double a = 0.012;

        double indicator = (qq > q0) ? 1.0 : 0.0;
        double h = price + gamma * price * indicator + a * qq;

        return Lambda * expSurvival(h, lambda_u);
    }
};

int main() {
    auto model = std::make_shared<ExpSmallQPiecewiseLambda>();

    Environment::Params params = Environment::defaultParams();
    params.numServers = 1;
    params.mu = 1.75;
    params.totalLen = 200;
    params.sc = 0.01;

    runSimulationToCsv(
        100,                      // totalExperiments
        200,                      // cycleNum
        10000000.0,               // totalT
        true,                     // nonIncrease
        "data_exp_piecewise",     // output folder
        params,
        model
    );

    return 0;
}