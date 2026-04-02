#pragma once

#include <random>
#include <vector>

#include "Environment.hpp"
#include "StateStats.hpp"

struct CycleResult {
    int state = 0;
    double totalRevenue = 0.0;
    double averageRevenue = 0.0;
};

struct RegenerativeCycleResult {
    int state = 0;
    double totalRevenue = 0.0;
    double averageRevenue = 0.0;
    double totalTime = 0.0;
};

class Simulator {
public:
    explicit Simulator(const Environment& env);

    CycleResult runCycle(int startState, double T, int tauThreshold, double rad,
                         std::vector<StateStats>& states);
    RegenerativeCycleResult runRegenerativeCycle(
        int startState, int tauThreshold, double rad,
        std::vector<StateStats>& states);

private:
    struct TransitResult {
        int nextState = 0;
        double nextTime = 0.0;
        double revenue = 0.0;
        bool stop = false;
    };

    TransitResult transit(int q, double T, int tauThreshold,
                          std::vector<StateStats>& states);

    const Environment& env_;
    std::mt19937 gen_;
    std::exponential_distribution<double> expDist_;
};
