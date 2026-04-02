#include "Bandit.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

Bandit::BestArmResult Bandit::findBestArm(const std::vector<StateStats>& states,
                                          const Environment& env, Mode mode) {
    const int len = static_cast<int>(states.size());
    std::vector<double> lowRates(len, 0.0);
    std::vector<double> highRates(len, 0.0);

    for (int i = 0; i < len; ++i) {
        if (mode == Mode::Rates) {
            lowRates[i] = states[i].hatLamLow();
            highRates[i] = states[i].hatLamHigh();
        } else {
            lowRates[i] = states[i].ucbLow();
            highRates[i] = states[i].ucbHigh();
        }
    }

    if (mode == Mode::NonIncUCB) {
        lowRates = makeNonIncreasing(lowRates);
        highRates = makeNonIncreasing(highRates);
    }

    std::vector<double> values(len, 0.0);
    for (int tau = 0; tau < len; ++tau) {
        values[tau] = calcRevenue(lowRates, highRates, env, tau);
    }

    int bestArm =
        static_cast<int>(std::distance(values.begin(),
                                       std::max_element(values.begin(),
                                                        values.end())));
    return {bestArm, values[bestArm], values};
}

std::vector<double> Bandit::makeNonIncreasing(std::vector<double> arr) {
    for (std::size_t i = 1; i < arr.size(); ++i) {
        if (arr[i] > arr[i - 1]) {
            arr[i] = arr[i - 1];
        }
    }
    return arr;
}

double Bandit::calcRevenue(const std::vector<double>& lowRates,
                           const std::vector<double>& highRates,
                           const Environment& env, int tau) {
    const int len = static_cast<int>(lowRates.size());
    std::vector<double> weights(len, 0.0);
    std::vector<double> profits(len, 0.0);
    weights[0] = 1.0;
    for (int i = 1; i <= tau && i < len; ++i) {
        weights[i] = weights[i - 1] * lowRates[i - 1] / env.muForQueue(i);
    }
    for (int i = tau + 1; i < len; ++i) {
        weights[i] = weights[i - 1] * highRates[i - 1] / env.muForQueue(i);
    }
    for (int i = 0; i < tau && i < len; ++i) {
        profits[i] = weights[i] * env.pc() * lowRates[i];
    }
    for (int i = tau; i < len; ++i) {
        profits[i] = weights[i] * env.pcHigh() * highRates[i];
    }
    double totalProfit =
        std::accumulate(profits.begin(), profits.end(), 0.0);
    double totalWeight =
        std::accumulate(weights.begin(), weights.end(), 0.0);
    return totalProfit / totalWeight;
}
