#include "Simulator.hpp"

#include <algorithm>
#include <limits>

Simulator::Simulator(const Environment& env)
    : env_(env), gen_(std::random_device{}()), expDist_(1.0) {}

Simulator::TransitResult Simulator::transit(int q, double T, int tauThreshold,
                                            std::vector<StateStats>& states) {
    double arrivalRate = 0.0;
    double serviceRate = 0.0;
    double price = env_.pc();
    PriceBand band = PriceBand::Low;

    if (q >= tauThreshold) {
        arrivalRate = env_.lambdaForPrice(env_.pcHigh(), q);
        serviceRate = env_.muForQueue(q);
        price = env_.pcHigh();
        band = PriceBand::High;
    } else if (q == 0) {
        arrivalRate = env_.lambdaForPrice(env_.pc(), q);
        serviceRate = 0.0;
    } else {
        arrivalRate = env_.lambdaForPrice(env_.pc(), q);
        serviceRate = env_.muForQueue(q);
    }

    double totalRate = arrivalRate + serviceRate;
    double nextTransitionTimeSpare = expDist_(gen_) / totalRate;

    if (nextTransitionTimeSpare <= T) {
        std::bernoulli_distribution arrivalDist(arrivalRate / totalRate);
        bool arrival = arrivalDist(gen_);
        int nextState = q + (arrival ? 1 : -1);
        states[std::clamp(q, 0, static_cast<int>(states.size()) - 1)]
            .recordSample(band, nextTransitionTimeSpare, arrival);
        double revenue = arrival ? price : 0.0;
        return {nextState, nextTransitionTimeSpare, revenue, false};
    }

    return {q, nextTransitionTimeSpare, 0.0, true};
}

CycleResult Simulator::runCycle(int startState, double T, int tauThreshold,
                                double rad, std::vector<StateStats>& states) {
    double cycleRevenue = 0.0;
    int state = startState;
    double residualTime = T;

    while (true) {
        TransitResult step =
            transit(state, residualTime, tauThreshold, states);
        if (!step.stop) {
            state = step.nextState;
            cycleRevenue += step.revenue;
            residualTime -= step.nextTime;
        } else {
            break;
        }
    }

    for (auto& s : states) {
        s.updateEstimates(rad);
    }

    return {state, cycleRevenue, cycleRevenue / T};
}

RegenerativeCycleResult Simulator::runRegenerativeCycle(
    int startState, int tauThreshold, double rad,
    std::vector<StateStats>& states) {
    constexpr double kNoTimeLimit =
        std::numeric_limits<double>::infinity();
    double cycleRevenue = 0.0;
    double elapsedTime = 0.0;
    int state = startState;
    bool leftZero = (state != 0);

    while (true) {
        TransitResult step = transit(state, kNoTimeLimit, tauThreshold, states);
        state = step.nextState;
        cycleRevenue += step.revenue;
        elapsedTime += step.nextTime;
        if (state == 0 && leftZero) {
            break;
        }
        if (state != 0) {
            leftZero = true;
        }
    }

    for (auto& s : states) {
        s.updateEstimates(rad);
    }

    double avgRevenue = elapsedTime > 0.0 ? (cycleRevenue / elapsedTime) : 0.0;
    return {state, cycleRevenue, avgRevenue, elapsedTime};
}
