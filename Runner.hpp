#pragma once

#include <memory>
#include <string>

#include "Environment.hpp"

// Reusable simulation runner that writes CSVs to outputDir.
int runSimulationToCsv(int totalExperiments, int cycleNum, double totalT,
                       bool nonIncrease, const std::string& outputDir,
                       const Environment::Params& envParams =
                           Environment::defaultParams(),
                       const Environment::LambdaConfig& lambdaCfg =
                           Environment::defaultLambdaConfig());
int runSimulationToCsv(
    int totalExperiments, int cycleNum, double totalT, bool nonIncrease,
    const std::string& outputDir, const Environment::Params& envParams,
    std::shared_ptr<const Environment::LambdaModel> lambdaModel);

// C-exported wrapper for Python (ctypes/ctypeslib) usage.
extern "C" int run_simulation(int totalExperiments, int cycleNum, double totalT,
                              int nonIncrease, const char* outputDir);
// Same as run_simulation, but allows passing custom Environment params (may be
// null to use defaults).
struct EnvParams {
    double sc;
    double ec;
    double pc;
    double mu;
    int totalLen;
    int numServers;
};
extern "C" int run_simulation_with_params(int totalExperiments, int cycleNum,
                                          double totalT, int nonIncrease,
                                          const EnvParams* params,
                                          const char* outputDir);
// Optional lambda model configuration to choose a built-in arrival-rate form.
struct LambdaConfig {
    int mode;                // matches Environment::LambdaMode underlying int
    double params[4];        // mode-specific parameters
    int paramCount;          // number of params supplied (<= 4)
};
extern "C" int run_simulation_with_lambda(
    int totalExperiments, int cycleNum, double totalT, int nonIncrease,
    const EnvParams* params, const LambdaConfig* lambdaCfg,
    const char* outputDir);

// Regenerative-cycle simulation (no totalT; each cycle ends when system empties).
int runSimulationRegenerativeToCsv(
    int totalExperiments, int cycleNum, bool nonIncrease,
    const std::string& outputDir,
    const Environment::Params& envParams = Environment::defaultParams(),
    const Environment::LambdaConfig& lambdaCfg =
        Environment::defaultLambdaConfig());
int runSimulationRegenerativeToCsv(
    int totalExperiments, int cycleNum, bool nonIncrease,
    const std::string& outputDir, const Environment::Params& envParams,
    std::shared_ptr<const Environment::LambdaModel> lambdaModel);
extern "C" int run_simulation_regenerative_with_lambda(
    int totalExperiments, int cycleNum, int nonIncrease,
    const EnvParams* params, const LambdaConfig* lambdaCfg,
    const char* outputDir);

// Standard-UCB over arms (average reward + c*sqrt(log t / n)).
int runStandardUcbToCsv(int totalExperiments, int cycleNum, double totalT,
                        int nArms, double ucbC, const std::string& outputDir,
                        const Environment::Params& envParams =
                            Environment::defaultParams(),
                        const Environment::LambdaConfig& lambdaCfg =
                            Environment::defaultLambdaConfig());
int runStandardUcbToCsv(
    int totalExperiments, int cycleNum, double totalT, int nArms, double ucbC,
    const std::string& outputDir, const Environment::Params& envParams,
    std::shared_ptr<const Environment::LambdaModel> lambdaModel);

extern "C" int run_standard_ucb(int totalExperiments, int cycleNum,
                                double totalT, int nArms, double ucbC,
                                const char* outputDir);
extern "C" int run_standard_ucb_with_params(int totalExperiments,
                                            int cycleNum, double totalT,
                                            int nArms, double ucbC,
                                            const EnvParams* params,
                                            const char* outputDir);
extern "C" int run_standard_ucb_with_lambda(
    int totalExperiments, int cycleNum, double totalT, int nArms, double ucbC,
    const EnvParams* params, const LambdaConfig* lambdaCfg,
    const char* outputDir);

// Standard-UCB with regenerative cycles (no totalT; each cycle ends when system empties).
int runStandardUcbRegenerativeToCsv(
    int totalExperiments, int cycleNum, int nArms, double ucbC,
    const std::string& outputDir,
    const Environment::Params& envParams = Environment::defaultParams(),
    const Environment::LambdaConfig& lambdaCfg =
        Environment::defaultLambdaConfig());
int runStandardUcbRegenerativeToCsv(
    int totalExperiments, int cycleNum, int nArms, double ucbC,
    const std::string& outputDir, const Environment::Params& envParams,
    std::shared_ptr<const Environment::LambdaModel> lambdaModel);
extern "C" int run_standard_ucb_regenerative_with_lambda(
    int totalExperiments, int cycleNum, int nArms, double ucbC,
    const EnvParams* params, const LambdaConfig* lambdaCfg,
    const char* outputDir);

// Expose theoretical optimum from Environment.
extern "C" int get_best_arm();
extern "C" double get_best_arm_value();
// Fill a caller-provided buffer with the true revenue curve (length = env.totalLen()).
// Returns the number of values written (0 on error if buffer is null or len <= 0).
extern "C" int get_real_values(double* buffer, int len);
// Same, but allows custom Environment params and lambda config.
extern "C" int get_real_values_with_lambda(const EnvParams* params,
                                           const LambdaConfig* lambdaCfg,
                                           double* buffer, int len);

// Expected cycle length/time (stationary, given a threshold tau).
extern "C" double get_expected_cycle_length(int tau);
extern "C" double get_expected_total_time(int cycleNum, int tau);
extern "C" double get_expected_cycle_length_with_lambda(
    const EnvParams* params, const LambdaConfig* lambdaCfg, int tau);
extern "C" double get_expected_total_time_with_lambda(
    const EnvParams* params, const LambdaConfig* lambdaCfg, int cycleNum,
    int tau);
