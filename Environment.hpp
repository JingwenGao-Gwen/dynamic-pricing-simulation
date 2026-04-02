#pragma once

#include <array>
#include <memory>
#include <vector>

class Environment {
public:
    class LambdaModel {
    public:
        virtual ~LambdaModel() = default;
        virtual double value(double price, int q, double sc) const = 0;
    };

    enum class LambdaMode { LinearLegacy = 0, PowerLaw = 1, Exponential = 2,
                            Normal = 3, Uniform = 4 };

    struct LambdaConfig {
        LambdaMode mode = LambdaMode::LinearLegacy;
        std::array<double, 4> params{}; // total 4 parameters at most
        int paramCount = 0;
    };

    struct Params {
        double sc = 0.01;
        double ec = 2.0;
        double pc = 1.0;
        double mu = 1.25;
        int totalLen = 200;
        int numServers = 10;
    };

    Environment();
    explicit Environment(const Params& params,
                         const LambdaConfig& lambdaCfg);
    explicit Environment(const Params& params,
                         std::shared_ptr<const LambdaModel> lambdaModel);

    static Params defaultParams() { return Params{}; }
    static LambdaConfig defaultLambdaConfig() { return LambdaConfig{}; }

    double muForQueue(int q) const;
    double lambdaForPrice(double price, int q) const;

    double bestArmValue() const { return bestValue_; }
    int bestArm() const { return bestArmIdx_; }
    const std::vector<double>& realValues() const { return realValues_; }
    double expectedCycleLength(int tau) const;
    double expectedTotalTime(int cycleNum, int tau) const;

    // Accessors for parameters
    double pc() const { return pc_; }
    double pcHigh() const { return pcHigh_; }
    double mu() const { return mu_; }
    int numServers() const { return numServers_; }
    int totalLen() const { return totalLen_; }

private:
    void initialize();

    double calcRevenue(int tau, const std::vector<double>& lowRates,
                       const std::vector<double>& highRates) const;

    // Model parameters
    double sc_ = 0.01;
    double ec_ = 2.0;
    double pc_ = 1.0;
    // double mu_ = 1.25/4;
    double mu_ = 1.25;
    double pcHigh_ = pc_ + ec_;
    int totalLen_ = 200;
    int numServers_ = 1;  // affect the actual service rate

    std::shared_ptr<const LambdaModel> lambdaModel_;

    std::vector<double> realValues_;
    int bestArmIdx_ = 0;
    double bestValue_ = 0.0;
};
