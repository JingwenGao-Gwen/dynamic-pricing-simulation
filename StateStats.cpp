#include "StateStats.hpp"

#include <cmath>

StateStats::StateStats() = default;

void StateStats::recordSample(PriceBand price, double expTime, bool arrival) {
    if (price == PriceBand::Low) {
        ++lowObs_;
        lowSumExp_ += expTime;
        lowSumArrival_ += arrival ? 1.0 : 0.0;
    } else {
        ++highObs_;
        highSumExp_ += expTime;
        highSumArrival_ += arrival ? 1.0 : 0.0;
    }
}

void StateStats::updateEstimates(double rad) {
    if (lowObs_ > 0) {
        double lowRate = static_cast<double>(lowObs_) / lowSumExp_;
        double lowProb = lowSumArrival_ / static_cast<double>(lowObs_);
        hatLamLow_ = lowRate * lowProb;
        double radius = std::sqrt(rad / static_cast<double>(lowObs_));
        ucbLow_ = hatLamLow_ + radius;
    }
    if (highObs_ > 0) {
        double highRate = static_cast<double>(highObs_) / highSumExp_;
        double highProb = highSumArrival_ / static_cast<double>(highObs_);
        hatLamHigh_ = highRate * highProb;
        double radius = std::sqrt(rad / static_cast<double>(highObs_));
        ucbHigh_ = hatLamHigh_ + radius;
    }
}
