#pragma once

#include <cstddef>

enum class PriceBand { Low, High };

class StateStats {
public:
    StateStats();

    void recordSample(PriceBand price, double expTime, bool arrival);
    void updateEstimates(double rad);

    double hatLamLow() const { return hatLamLow_; }
    double hatLamHigh() const { return hatLamHigh_; }
    double ucbLow() const { return ucbLow_; }
    double ucbHigh() const { return ucbHigh_; }
    int lowObs() const { return lowObs_; }
    int highObs() const { return highObs_; }

private:
    int lowObs_ = 0;
    int highObs_ = 0;
    double lowSumExp_ = 0.0;
    double highSumExp_ = 0.0;
    double lowSumArrival_ = 0.0;
    double highSumArrival_ = 0.0;

    double hatLamLow_ = 0.0;
    double hatLamHigh_ = 0.0;
    double ucbLow_ = 5.0;
    double ucbHigh_ = 5.0;
};
