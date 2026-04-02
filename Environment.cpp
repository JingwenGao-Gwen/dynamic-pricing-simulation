#include "Environment.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace {
double linLam(double p, double w, double sc) {
    return 4.0 / std::pow(p + sc * w, 2.0);
}

// double tailPowerLaw(double u, double alpha, double c) {
double tailPowerLaw(double u, double alpha, double c = 1.0) {
    if (u <= 0.0) {
        return 1.0;
    }
    if (u < 1.0) {
        return 1.0;
    }
    if (alpha <= 0.0) {
        alpha = 1.0;
    }
    if (c < 0.0) {
        c = 0.0;
    }
    return c * std::pow(u, -alpha);  // Pareto with xm=1
}

double tailExponential(double u, double mean) {
    if (u <= 0.0) {
        return 1.0;
    }
    if (mean <= 0.0) {
        mean = 1.0;
    }
    return std::exp(-u / mean);
}

double tailNormal(double u, double mu, double sigma) {
    if (sigma <= 0.0) {
        sigma = 1.0;
    }
    double z = (u - mu) / (sigma * std::sqrt(2.0));
    double cdf = 0.5 * (1.0 + std::erf(z));
    double tail = 1.0 - cdf;
    if (tail < 0.0) tail = 0.0;
    if (tail > 1.0) tail = 1.0;
    return tail;
}

double tailUniform(double u, double a, double b) {
    if (b < a) std::swap(a, b);
    if (u <= a) return 1.0;
    if (u >= b) return 0.0;
    double span = b - a;
    if (span <= 0.0) return 0.0;
    return 1.0 - ((u - a) / span);
}

class LinearLegacyModel final : public Environment::LambdaModel {
public:
    double value(double price, int q, double sc) const override {
        int w = std::max(q, 0);
        return linLam(price, w, sc);
    }
};

class PowerLawModel final : public Environment::LambdaModel {
public:
    PowerLawModel(double alpha, double c) : alpha_(alpha), c_(c) {}

    double value(double price, int q, double sc) const override {
        int w = std::max(q, 0);
        double u = price + sc * static_cast<double>(w);
        return tailPowerLaw(u, alpha_, c_);
    }

private:
    double alpha_;
    double c_;
};

class ExponentialModel final : public Environment::LambdaModel {
public:
    explicit ExponentialModel(double mean) : mean_(mean) {}

    double value(double price, int q, double sc) const override {
        int w = std::max(q, 0);
        double u = price + sc * static_cast<double>(w);
        return tailExponential(u, mean_);
    }

private:
    double mean_;
};

class NormalModel final : public Environment::LambdaModel {
public:
    NormalModel(double mu, double sigma) : mu_(mu), sigma_(sigma) {}

    double value(double price, int q, double sc) const override {
        int w = std::max(q, 0);
        double u = price + sc * static_cast<double>(w);
        return tailNormal(u, mu_, sigma_);
    }

private:
    double mu_;
    double sigma_;
};

class UniformModel final : public Environment::LambdaModel {
public:
    UniformModel(double a, double b) : a_(a), b_(b) {}

    double value(double price, int q, double sc) const override {
        int w = std::max(q, 0);
        double u = price + sc * static_cast<double>(w);
        return tailUniform(u, a_, b_);
    }

private:
    double a_;
    double b_;
};

std::shared_ptr<const Environment::LambdaModel> makeLambdaModel(
    const Environment::LambdaConfig& cfg) {
    switch (cfg.mode) {
    case Environment::LambdaMode::LinearLegacy:
        return std::make_shared<LinearLegacyModel>();
    case Environment::LambdaMode::PowerLaw: {
        double alpha = cfg.paramCount >= 1 ? cfg.params[0] : 1.0;
        double c = cfg.paramCount >= 2 ? cfg.params[1] : 1.0;
        return std::make_shared<PowerLawModel>(alpha, c);
    }
    case Environment::LambdaMode::Exponential: {
        double mean = cfg.paramCount >= 1 ? cfg.params[0] : 1.0;
        return std::make_shared<ExponentialModel>(mean);
    }
    case Environment::LambdaMode::Normal: {
        double mu = cfg.paramCount >= 1 ? cfg.params[0] : 0.0;
        double sigma = cfg.paramCount >= 2 ? cfg.params[1] : 1.0;
        return std::make_shared<NormalModel>(mu, sigma);
    }
    case Environment::LambdaMode::Uniform: {
        double a = cfg.paramCount >= 1 ? cfg.params[0] : 0.0;
        double b = cfg.paramCount >= 2 ? cfg.params[1] : 1.0;
        return std::make_shared<UniformModel>(a, b);
    }
    }
    return std::make_shared<LinearLegacyModel>();
}
}  // namespace

Environment::Environment() : Environment(Params{}, LambdaConfig{}) {}

Environment::Environment(const Params& params,
                         const LambdaConfig& lambdaCfg)
    : sc_(params.sc),
      ec_(params.ec),
      pc_(params.pc),
      mu_(params.mu),
      pcHigh_(pc_ + ec_),
      totalLen_(params.totalLen),
      numServers_(params.numServers),
      lambdaModel_(makeLambdaModel(lambdaCfg)) {
    initialize();
}

Environment::Environment(const Params& params,
                         std::shared_ptr<const LambdaModel> lambdaModel)
    : sc_(params.sc),
      ec_(params.ec),
      pc_(params.pc),
      mu_(params.mu),
      pcHigh_(pc_ + ec_),
      totalLen_(params.totalLen),
      numServers_(params.numServers),
      lambdaModel_(lambdaModel ? lambdaModel
                               : makeLambdaModel(LambdaConfig{})) {
    initialize();
}

void Environment::initialize() {
    realValues_.resize(totalLen_);
    std::vector<double> lowRates(totalLen_);
    std::vector<double> highRates(totalLen_);
    for (int i = 0; i < totalLen_; ++i) {
        lowRates[i] = lambdaForPrice(pc_, i);
        highRates[i] = lambdaForPrice(pcHigh_, i);
    }
    for (int tau = 0; tau < totalLen_; ++tau) {
        realValues_[tau] = calcRevenue(tau, lowRates, highRates);
    }
    bestArmIdx_ = static_cast<int>(std::distance(
        realValues_.begin(),
        std::max_element(realValues_.begin(), realValues_.end())));
    bestValue_ = realValues_[bestArmIdx_];
}

double Environment::muForQueue(int q) const {
    if (q < numServers_) {
        return static_cast<double>(q) * mu_ / static_cast<double>(numServers_);
    }
    return mu_;
}

double Environment::lambdaForPrice(double price, int q) const {
    if (!lambdaModel_) {
        return 0.0;
    }
    return lambdaModel_->value(price, q, sc_);
}

double Environment::calcRevenue(int tau, const std::vector<double>& lowRates,
                                const std::vector<double>& highRates) const {
    const int len = static_cast<int>(lowRates.size());
    std::vector<double> weights(len, 0.0);
    std::vector<double> profits(len, 0.0);
    weights[0] = 1.0;
    for (int i = 1; i <= tau && i < len; ++i) {
        weights[i] = weights[i - 1] * lowRates[i - 1] / muForQueue(i);
    }
    for (int i = tau + 1; i < len; ++i) {
        weights[i] = weights[i - 1] * highRates[i - 1] / muForQueue(i);
    }
    for (int i = 0; i < tau && i < len; ++i) {
        profits[i] = weights[i] * pc_ * lowRates[i];
    }
    for (int i = tau; i < len; ++i) {
        profits[i] = weights[i] * pcHigh_ * highRates[i];
    }
    double totalProfit =
        std::accumulate(profits.begin(), profits.end(), 0.0);
    double totalWeight =
        std::accumulate(weights.begin(), weights.end(), 0.0);
    return totalProfit / totalWeight;
}

double Environment::expectedCycleLength(int tau) const {
    const int len = totalLen_;
    std::vector<double> lowRates(len);
    std::vector<double> highRates(len);
    for (int i = 0; i < len; ++i) {
        lowRates[i] = lambdaForPrice(pc_, i);
        highRates[i] = lambdaForPrice(pcHigh_, i);
    }
    std::vector<double> weights(len, 0.0);
    weights[0] = 1.0;
    for (int i = 1; i <= tau && i < len; ++i) {
        weights[i] = weights[i - 1] * lowRates[i - 1] / muForQueue(i);
    }
    for (int i = tau + 1; i < len; ++i) {
        weights[i] = weights[i - 1] * highRates[i - 1] / muForQueue(i);
    }
    double totalWeight =
        std::accumulate(weights.begin(), weights.end(), 0.0);
    double lambda0 = (tau <= 0) ? highRates[0] : lowRates[0];
    if (lambda0 <= 0.0) {
        return std::numeric_limits<double>::infinity();
    }
    return totalWeight / lambda0;
}

double Environment::expectedTotalTime(int cycleNum, int tau) const {
    if (cycleNum <= 0) {
        return 0.0;
    }
    double cycleLen = expectedCycleLength(tau);
    if (!std::isfinite(cycleLen)) {
        return cycleLen;
    }
    return cycleLen * static_cast<double>(cycleNum);
}
