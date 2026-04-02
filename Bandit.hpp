#pragma once

#include <vector>

#include "Environment.hpp"
#include "StateStats.hpp"

class Bandit {
public:
    enum class Mode { Rates, UCB, NonIncUCB };

    struct BestArmResult {
        int bestArm = 0;
        double bestValue = 0.0;
        std::vector<double> values;
    };

    static BestArmResult findBestArm(const std::vector<StateStats>& states,
                                     const Environment& env, Mode mode);

private:
    static std::vector<double> makeNonIncreasing(std::vector<double> arr);
    static double calcRevenue(const std::vector<double>& lowRates,
                              const std::vector<double>& highRates,
                              const Environment& env, int tau);
};
