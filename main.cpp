#include <algorithm>
#include <memory>

#include "Runner.hpp"

class TestLambda final : public Environment::LambdaModel {
public:
    double value(double price, int q, double sc) const override {
        int w = std::max(q, 0);
        double u = price + sc * static_cast<double>(w);
        return 1.0 / (1.0 + u);
    }
};

int main() {
    Environment::Params params = Environment::defaultParams();
    auto model = std::make_shared<TestLambda>();

    return runSimulationToCsv(/*totalExperiments=*/100,
                              /*cycleNum=*/200,
                              /*totalT=*/1000.0,
                              /*nonIncrease=*/true,
                              /*outputDir=*/"data",
                              /*envParams=*/params,
                              /*lambdaModel=*/model);
}
