#include "Runner.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "Bandit.hpp"
#include "Environment.hpp"
#include "Simulator.hpp"

namespace {

int runSimulationToCsvWithEnv(Environment& env, int totalExperiments,
                              int cycleNum, double totalT, bool nonIncrease,
                              const std::string& outputDir) {
    Simulator simulator(env);

    const double rad = 1.5 * std::log(totalT);
    const double T = totalT / static_cast<double>(cycleNum);
    const double bestVal = env.bestArmValue();
    const std::vector<double>& trueValues = env.realValues();

    std::filesystem::create_directories(outputDir);
    std::ofstream regretsFile(outputDir + "/regrets.csv");
    std::ofstream timesFile(outputDir + "/times.csv");
    std::ofstream armsFile(outputDir + "/arms.csv");

    auto showProgress = [totalExperiments](int done) {
        const int barWidth = 30;
        double ratio =
            static_cast<double>(done) / static_cast<double>(totalExperiments);
        int filled = static_cast<int>(ratio * barWidth);
        std::cout << "\r[";
        std::cout << std::string(filled, '#') << std::string(barWidth - filled,
                                                             '.');
        std::cout << "] " << done << "/" << totalExperiments << std::flush;
        if (done == totalExperiments) {
            std::cout << std::endl;
        }
    };

    auto writeHeader = [cycleNum](std::ofstream& out) {
        out << "cycle_index";
        for (int i = 0; i < cycleNum; ++i) {
            out << ",period_" << i;
        }
        out << "\n";
    };

    writeHeader(regretsFile);
    writeHeader(timesFile);
    writeHeader(armsFile);

    constexpr int kFlushEvery = 10;

    for (int exp = 0; exp < totalExperiments; ++exp) {
        showProgress(exp);
        std::vector<StateStats> states(env.totalLen());
        int q = 0;
        std::vector<double> regrets;
        std::vector<double> times;
        std::vector<int> arms;

        int hatBest = 0;
        for (int k = 0; k < cycleNum; ++k) {
            if (k == 0) {
                hatBest = 0;
            } else if (k == 1) {
                // hatBest = 50; // 120 before
                hatBest = 120; 
            }

            arms.push_back(hatBest);
            CycleResult result =
                simulator.runCycle(q, T, hatBest, rad, states);
            q = result.state;
            // Use realized (sample) regret to mirror the legacy Python behavior.
            double instRegret = bestVal * T - result.totalRevenue;
            regrets.push_back(instRegret);

            Bandit::Mode mode =
                nonIncrease ? Bandit::Mode::NonIncUCB : Bandit::Mode::UCB;
            Bandit::BestArmResult best =
                Bandit::findBestArm(states, env, mode);
            hatBest = best.bestArm;
            times.push_back((k + 1) * T);
        }

        std::partial_sum(regrets.begin(), regrets.end(), regrets.begin());

        regretsFile << exp;
        timesFile << exp;
        armsFile << exp;
        for (int i = 0; i < cycleNum; ++i) {
            regretsFile << "," << regrets[i];
            timesFile << "," << times[i];
            armsFile << "," << arms[i];
        }
        regretsFile << "\n";
        timesFile << "\n";
        armsFile << "\n";

        if ((exp + 1) % kFlushEvery == 0) {
            regretsFile.flush();
            timesFile.flush();
            armsFile.flush();
        }
    }
    showProgress(totalExperiments);
    return 0;
}

int runSimulationRegenerativeToCsvWithEnv(Environment& env,
                                          int totalExperiments, int cycleNum,
                                          bool nonIncrease,
                                          const std::string& outputDir) {
    Simulator simulator(env);

    const double rad =
        1.5 * std::log(static_cast<double>(std::max(1, cycleNum)));
    const double bestVal = env.bestArmValue();

    std::filesystem::create_directories(outputDir);
    std::ofstream regretsFile(outputDir + "/regrets.csv");
    std::ofstream timesFile(outputDir + "/times.csv");
    std::ofstream armsFile(outputDir + "/arms.csv");
    std::ofstream cycleLengthsFile(outputDir + "/cycle_lengths.csv");

    auto showProgress = [totalExperiments](int done) {
        const int barWidth = 30;
        double ratio =
            static_cast<double>(done) / static_cast<double>(totalExperiments);
        int filled = static_cast<int>(ratio * barWidth);
        std::cout << "\r[";
        std::cout << std::string(filled, '#') << std::string(barWidth - filled,
                                                             '.');
        std::cout << "] " << done << "/" << totalExperiments << std::flush;
        if (done == totalExperiments) {
            std::cout << std::endl;
        }
    };

    auto writeHeader = [cycleNum](std::ofstream& out) {
        out << "cycle_index";
        for (int i = 0; i < cycleNum; ++i) {
            out << ",period_" << i;
        }
        out << "\n";
    };

    writeHeader(regretsFile);
    writeHeader(timesFile);
    writeHeader(armsFile);
    writeHeader(cycleLengthsFile);

    constexpr int kFlushEvery = 10;

    for (int exp = 0; exp < totalExperiments; ++exp) {
        showProgress(exp);
        std::vector<StateStats> states(env.totalLen());
        std::vector<double> regrets;
        std::vector<double> times;
        std::vector<int> arms;
        std::vector<double> cycleLengths;

        double cumulativeTime = 0.0;
        int hatBest = 0;
        for (int k = 0; k < cycleNum; ++k) {
            if (k == 0) {
                hatBest = 0;
            } else if (k == 1) {
                hatBest = 120;
            }

            arms.push_back(hatBest);
            RegenerativeCycleResult result =
                simulator.runRegenerativeCycle(0, hatBest, rad, states);
            double instRegret =
                bestVal * result.totalTime - result.totalRevenue;
            regrets.push_back(instRegret);
            cumulativeTime += result.totalTime;
            times.push_back(cumulativeTime);
            cycleLengths.push_back(result.totalTime);

            Bandit::Mode mode =
                nonIncrease ? Bandit::Mode::NonIncUCB : Bandit::Mode::UCB;
            Bandit::BestArmResult best =
                Bandit::findBestArm(states, env, mode);
            hatBest = best.bestArm;
        }

        std::partial_sum(regrets.begin(), regrets.end(), regrets.begin());

        regretsFile << exp;
        timesFile << exp;
        armsFile << exp;
        cycleLengthsFile << exp;
        for (int i = 0; i < cycleNum; ++i) {
            regretsFile << "," << regrets[i];
            timesFile << "," << times[i];
            armsFile << "," << arms[i];
            cycleLengthsFile << "," << cycleLengths[i];
        }
        regretsFile << "\n";
        timesFile << "\n";
        armsFile << "\n";
        cycleLengthsFile << "\n";

        if ((exp + 1) % kFlushEvery == 0) {
            regretsFile.flush();
            timesFile.flush();
            armsFile.flush();
            cycleLengthsFile.flush();
        }
    }
    showProgress(totalExperiments);
    return 0;
}

int runStandardUcbToCsvWithEnv(Environment& env, int totalExperiments,
                               int cycleNum, double totalT, int nArms,
                               double ucbC, const std::string& outputDir) {
    Simulator simulator(env);

    nArms = std::max(1, std::min(nArms, env.totalLen()));
    const double T = totalT / static_cast<double>(cycleNum);
    const double bestVal = env.bestArmValue();
    const std::vector<double>& trueValues = env.realValues();

    std::filesystem::create_directories(outputDir);
    std::ofstream regretsFile(outputDir + "/regrets.csv");
    std::ofstream timesFile(outputDir + "/times.csv");
    std::ofstream armsFile(outputDir + "/arms.csv");

    auto showProgress = [totalExperiments](int done) {
        const int barWidth = 30;
        double ratio =
            static_cast<double>(done) / static_cast<double>(totalExperiments);
        int filled = static_cast<int>(ratio * barWidth);
        std::cout << "\r[";
        std::cout << std::string(filled, '#') << std::string(barWidth - filled,
                                                             '.');
        std::cout << "] " << done << "/" << totalExperiments << std::flush;
        if (done == totalExperiments) {
            std::cout << std::endl;
        }
    };

    auto writeHeader = [cycleNum](std::ofstream& out) {
        out << "cycle_index";
        for (int i = 0; i < cycleNum; ++i) {
            out << ",period_" << i;
        }
        out << "\n";
    };

    writeHeader(regretsFile);
    writeHeader(timesFile);
    writeHeader(armsFile);

    constexpr int kFlushEvery = 10;

    for (int exp = 0; exp < totalExperiments; ++exp) {
        showProgress(exp);
        std::vector<StateStats> states(env.totalLen());
        int q = 0;
        std::vector<double> regrets;
        std::vector<double> times;
        std::vector<int> arms;

        std::vector<int> armCounts(nArms, 0);
        std::vector<double> armRewards(nArms, 0.0);
        std::vector<double> armAvgRewards(nArms, 0.0);

        for (int k = 0; k < cycleNum; ++k) {
            int selected = 0;
            if (k < nArms) {
                selected = k;  // try each arm once
            } else {
                std::vector<double> ucbVals(nArms, 0.0);
                for (int i = 0; i < nArms; ++i) {
                    double explore = ucbC * std::sqrt(std::log(k + 1.0) /
                                                      (armCounts[i] + 1e-9));
                    ucbVals[i] = armAvgRewards[i] + explore;
                }
                selected = static_cast<int>(std::distance(
                    ucbVals.begin(),
                    std::max_element(ucbVals.begin(), ucbVals.end())));
            }

            arms.push_back(selected);
            CycleResult result =
                simulator.runCycle(q, T, selected, /*rad=*/0.0, states);
            q = result.state;
            double reward = result.totalRevenue;

            armCounts[selected] += 1;
            armRewards[selected] += reward;
            armAvgRewards[selected] =
                armRewards[selected] / static_cast<double>(armCounts[selected]);

            // Use realized (sample) regret to mirror the legacy Python behavior.
            double instRegret = bestVal * T - reward;
            regrets.push_back(instRegret);
            times.push_back((k + 1) * T);
        }

        std::partial_sum(regrets.begin(), regrets.end(), regrets.begin());

        regretsFile << exp;
        timesFile << exp;
        armsFile << exp;
        for (int i = 0; i < cycleNum; ++i) {
            regretsFile << "," << regrets[i];
            timesFile << "," << times[i];
            armsFile << "," << arms[i];
        }
        regretsFile << "\n";
        timesFile << "\n";
        armsFile << "\n";

        if ((exp + 1) % kFlushEvery == 0) {
            regretsFile.flush();
            timesFile.flush();
            armsFile.flush();
        }
    }
    showProgress(totalExperiments);
    return 0;
}

int runStandardUcbRegenerativeToCsvWithEnv(Environment& env,
                                           int totalExperiments, int cycleNum,
                                           int nArms, double ucbC,
                                           const std::string& outputDir) {
    Simulator simulator(env);

    nArms = std::max(1, std::min(nArms, env.totalLen()));
    const double bestVal = env.bestArmValue();

    std::filesystem::create_directories(outputDir);
    std::ofstream regretsFile(outputDir + "/regrets.csv");
    std::ofstream timesFile(outputDir + "/times.csv");
    std::ofstream armsFile(outputDir + "/arms.csv");
    std::ofstream cycleLengthsFile(outputDir + "/cycle_lengths.csv");

    auto showProgress = [totalExperiments](int done) {
        const int barWidth = 30;
        double ratio =
            static_cast<double>(done) / static_cast<double>(totalExperiments);
        int filled = static_cast<int>(ratio * barWidth);
        std::cout << "\r[";
        std::cout << std::string(filled, '#') << std::string(barWidth - filled,
                                                             '.');
        std::cout << "] " << done << "/" << totalExperiments << std::flush;
        if (done == totalExperiments) {
            std::cout << std::endl;
        }
    };

    auto writeHeader = [cycleNum](std::ofstream& out) {
        out << "cycle_index";
        for (int i = 0; i < cycleNum; ++i) {
            out << ",period_" << i;
        }
        out << "\n";
    };

    writeHeader(regretsFile);
    writeHeader(timesFile);
    writeHeader(armsFile);
    writeHeader(cycleLengthsFile);

    constexpr int kFlushEvery = 10;

    for (int exp = 0; exp < totalExperiments; ++exp) {
        showProgress(exp);
        std::vector<StateStats> states(env.totalLen());
        std::vector<double> regrets;
        std::vector<double> times;
        std::vector<int> arms;
        std::vector<double> cycleLengths;

        std::vector<int> armCounts(nArms, 0);
        std::vector<double> armRewards(nArms, 0.0);
        std::vector<double> armAvgRewards(nArms, 0.0);

        double cumulativeTime = 0.0;
        for (int k = 0; k < cycleNum; ++k) {
            int selected = 0;
            if (k < nArms) {
                selected = k;  // try each arm once
            } else {
                std::vector<double> ucbVals(nArms, 0.0);
                for (int i = 0; i < nArms; ++i) {
                    double explore = ucbC * std::sqrt(std::log(k + 1.0) /
                                                      (armCounts[i] + 1e-9));
                    ucbVals[i] = armAvgRewards[i] + explore;
                }
                selected = static_cast<int>(std::distance(
                    ucbVals.begin(),
                    std::max_element(ucbVals.begin(), ucbVals.end())));
            }

            arms.push_back(selected);
            RegenerativeCycleResult result =
                simulator.runRegenerativeCycle(0, selected, /*rad=*/0.0,
                                               states);
            double reward = result.totalRevenue;

            armCounts[selected] += 1;
            armRewards[selected] += reward;
            armAvgRewards[selected] =
                armRewards[selected] / static_cast<double>(armCounts[selected]);

            double instRegret =
                bestVal * result.totalTime - result.totalRevenue;
            regrets.push_back(instRegret);
            cumulativeTime += result.totalTime;
            times.push_back(cumulativeTime);
            cycleLengths.push_back(result.totalTime);
        }

        std::partial_sum(regrets.begin(), regrets.end(), regrets.begin());

        regretsFile << exp;
        timesFile << exp;
        armsFile << exp;
        cycleLengthsFile << exp;
        for (int i = 0; i < cycleNum; ++i) {
            regretsFile << "," << regrets[i];
            timesFile << "," << times[i];
            armsFile << "," << arms[i];
            cycleLengthsFile << "," << cycleLengths[i];
        }
        regretsFile << "\n";
        timesFile << "\n";
        armsFile << "\n";
        cycleLengthsFile << "\n";

        if ((exp + 1) % kFlushEvery == 0) {
            regretsFile.flush();
            timesFile.flush();
            armsFile.flush();
            cycleLengthsFile.flush();
        }
    }
    showProgress(totalExperiments);
    return 0;
}

Environment::Params toEnvParams(const EnvParams* params) {
    if (params == nullptr) {
        return Environment::defaultParams();
    }
    return Environment::Params{params->sc,        params->ec,    params->pc,
                               params->mu,        params->totalLen,
                               params->numServers};
}

Environment::LambdaConfig toLambdaConfig(const LambdaConfig* cfg) {
    if (cfg == nullptr) {
        return Environment::defaultLambdaConfig();
    }
    Environment::LambdaConfig out;
    out.mode = static_cast<Environment::LambdaMode>(cfg->mode);
    out.paramCount = std::max(0, std::min(cfg->paramCount, 4));
    for (int i = 0; i < out.paramCount; ++i) {
        out.params[i] = cfg->params[i];
    }
    return out;
}
}  // namespace

int runSimulationToCsv(int totalExperiments, int cycleNum, double totalT,
                       bool nonIncrease, const std::string& outputDir,
                       const Environment::Params& envParams,
                       const Environment::LambdaConfig& lambdaCfg) {
    Environment env(envParams, lambdaCfg);
    return runSimulationToCsvWithEnv(env, totalExperiments, cycleNum, totalT,
                                     nonIncrease, outputDir);
}

int runSimulationToCsv(
    int totalExperiments, int cycleNum, double totalT, bool nonIncrease,
    const std::string& outputDir, const Environment::Params& envParams,
    std::shared_ptr<const Environment::LambdaModel> lambdaModel) {
    Environment env(envParams, lambdaModel);
    return runSimulationToCsvWithEnv(env, totalExperiments, cycleNum, totalT,
                                     nonIncrease, outputDir);
}

int runSimulationRegenerativeToCsv(
    int totalExperiments, int cycleNum, bool nonIncrease,
    const std::string& outputDir, const Environment::Params& envParams,
    const Environment::LambdaConfig& lambdaCfg) {
    Environment env(envParams, lambdaCfg);
    return runSimulationRegenerativeToCsvWithEnv(env, totalExperiments, cycleNum,
                                                 nonIncrease, outputDir);
}

int runSimulationRegenerativeToCsv(
    int totalExperiments, int cycleNum, bool nonIncrease,
    const std::string& outputDir, const Environment::Params& envParams,
    std::shared_ptr<const Environment::LambdaModel> lambdaModel) {
    Environment env(envParams, lambdaModel);
    return runSimulationRegenerativeToCsvWithEnv(env, totalExperiments, cycleNum,
                                                 nonIncrease, outputDir);
}

int runStandardUcbToCsv(int totalExperiments, int cycleNum, double totalT,
                        int nArms, double ucbC,
                        const std::string& outputDir,
                        const Environment::Params& envParams,
                        const Environment::LambdaConfig& lambdaCfg) {
    Environment env(envParams, lambdaCfg);
    return runStandardUcbToCsvWithEnv(env, totalExperiments, cycleNum, totalT,
                                      nArms, ucbC, outputDir);
}

int runStandardUcbToCsv(
    int totalExperiments, int cycleNum, double totalT, int nArms, double ucbC,
    const std::string& outputDir, const Environment::Params& envParams,
    std::shared_ptr<const Environment::LambdaModel> lambdaModel) {
    Environment env(envParams, lambdaModel);
    return runStandardUcbToCsvWithEnv(env, totalExperiments, cycleNum, totalT,
                                      nArms, ucbC, outputDir);
}

int runStandardUcbRegenerativeToCsv(
    int totalExperiments, int cycleNum, int nArms, double ucbC,
    const std::string& outputDir, const Environment::Params& envParams,
    const Environment::LambdaConfig& lambdaCfg) {
    Environment env(envParams, lambdaCfg);
    return runStandardUcbRegenerativeToCsvWithEnv(
        env, totalExperiments, cycleNum, nArms, ucbC, outputDir);
}

int runStandardUcbRegenerativeToCsv(
    int totalExperiments, int cycleNum, int nArms, double ucbC,
    const std::string& outputDir, const Environment::Params& envParams,
    std::shared_ptr<const Environment::LambdaModel> lambdaModel) {
    Environment env(envParams, lambdaModel);
    return runStandardUcbRegenerativeToCsvWithEnv(
        env, totalExperiments, cycleNum, nArms, ucbC, outputDir);
}

extern "C" int run_simulation(int totalExperiments, int cycleNum, double totalT,
                              int nonIncrease, const char* outputDir) {
    try {
        std::string dir = outputDir ? std::string(outputDir) : "data";
        if (dir.empty()) {
            dir = "data";
        }
        std::filesystem::create_directories(dir);
        bool enforceNonIncrease = nonIncrease != 0;
        return runSimulationToCsv(totalExperiments, cycleNum, totalT,
                                  enforceNonIncrease, dir,
                                  Environment::defaultParams(),
                                  Environment::defaultLambdaConfig());
    } catch (const std::exception& ex) {
        std::cerr << "run_simulation failed: " << ex.what() << std::endl;
        return -1;
    } catch (...) {
        std::cerr << "run_simulation failed: unknown error" << std::endl;
        return -1;
    }
}

extern "C" int run_simulation_with_params(int totalExperiments, int cycleNum,
                                          double totalT, int nonIncrease,
                                          const EnvParams* params,
                                          const char* outputDir) {
    try {
        std::string dir = outputDir ? std::string(outputDir) : "data";
        if (dir.empty()) {
            dir = "data";
        }
        std::filesystem::create_directories(dir);
        bool enforceNonIncrease = nonIncrease != 0;
        Environment::Params envParams = toEnvParams(params);
        return runSimulationToCsv(totalExperiments, cycleNum, totalT,
                                  enforceNonIncrease, dir, envParams,
                                  Environment::defaultLambdaConfig());
    } catch (const std::exception& ex) {
        std::cerr << "run_simulation_with_params failed: " << ex.what()
                  << std::endl;
        return -1;
    } catch (...) {
        std::cerr << "run_simulation_with_params failed: unknown error"
                  << std::endl;
        return -1;
    }
}

extern "C" int run_simulation_with_lambda(
    int totalExperiments, int cycleNum, double totalT, int nonIncrease,
    const EnvParams* params, const LambdaConfig* lambdaCfg,
    const char* outputDir) {
    try {
        std::string dir = outputDir ? std::string(outputDir) : "data";
        if (dir.empty()) {
            dir = "data";
        }
        std::filesystem::create_directories(dir);
        bool enforceNonIncrease = nonIncrease != 0;
        Environment::Params envParams = toEnvParams(params);
        Environment::LambdaConfig lam = toLambdaConfig(lambdaCfg);
        return runSimulationToCsv(totalExperiments, cycleNum, totalT,
                                  enforceNonIncrease, dir, envParams, lam);
    } catch (const std::exception& ex) {
        std::cerr << "run_simulation_with_lambda failed: " << ex.what()
                  << std::endl;
        return -1;
    } catch (...) {
        std::cerr << "run_simulation_with_lambda failed: unknown error"
                  << std::endl;
        return -1;
    }
}

extern "C" int run_simulation_regenerative_with_lambda(
    int totalExperiments, int cycleNum, int nonIncrease,
    const EnvParams* params, const LambdaConfig* lambdaCfg,
    const char* outputDir) {
    try {
        std::string dir = outputDir ? std::string(outputDir) : "data";
        if (dir.empty()) {
            dir = "data";
        }
        std::filesystem::create_directories(dir);
        bool enforceNonIncrease = nonIncrease != 0;
        Environment::Params envParams = toEnvParams(params);
        Environment::LambdaConfig lam = toLambdaConfig(lambdaCfg);
        return runSimulationRegenerativeToCsv(totalExperiments, cycleNum,
                                              enforceNonIncrease, dir,
                                              envParams, lam);
    } catch (const std::exception& ex) {
        std::cerr << "run_simulation_regenerative_with_lambda failed: "
                  << ex.what() << std::endl;
        return -1;
    } catch (...) {
        std::cerr << "run_simulation_regenerative_with_lambda failed: unknown error"
                  << std::endl;
        return -1;
    }
}

extern "C" int run_standard_ucb(int totalExperiments, int cycleNum,
                                double totalT, int nArms, double ucbC,
                                const char* outputDir) {
    try {
        std::string dir = outputDir ? std::string(outputDir) : "data";
        if (dir.empty()) {
            dir = "data";
        }
        std::filesystem::create_directories(dir);
        return runStandardUcbToCsv(totalExperiments, cycleNum, totalT, nArms,
                                   ucbC, dir, Environment::defaultParams(),
                                   Environment::defaultLambdaConfig());
    } catch (const std::exception& ex) {
        std::cerr << "run_standard_ucb failed: " << ex.what() << std::endl;
        return -1;
    } catch (...) {
        std::cerr << "run_standard_ucb failed: unknown error" << std::endl;
        return -1;
    }
}

extern "C" int run_standard_ucb_with_params(int totalExperiments,
                                            int cycleNum, double totalT,
                                            int nArms, double ucbC,
                                            const EnvParams* params,
                                            const char* outputDir) {
    try {
        std::string dir = outputDir ? std::string(outputDir) : "data";
        if (dir.empty()) {
            dir = "data";
        }
        std::filesystem::create_directories(dir);
        Environment::Params envParams = toEnvParams(params);
        return runStandardUcbToCsv(totalExperiments, cycleNum, totalT, nArms,
                                   ucbC, dir, envParams,
                                   Environment::defaultLambdaConfig());
    } catch (const std::exception& ex) {
        std::cerr << "run_standard_ucb_with_params failed: " << ex.what()
                  << std::endl;
        return -1;
    } catch (...) {
        std::cerr << "run_standard_ucb_with_params failed: unknown error"
                  << std::endl;
        return -1;
    }
}

extern "C" int run_standard_ucb_with_lambda(
    int totalExperiments, int cycleNum, double totalT, int nArms, double ucbC,
    const EnvParams* params, const LambdaConfig* lambdaCfg,
    const char* outputDir) {
    try {
        std::string dir = outputDir ? std::string(outputDir) : "data";
        if (dir.empty()) {
            dir = "data";
        }
        std::filesystem::create_directories(dir);
        Environment::Params envParams = toEnvParams(params);
        Environment::LambdaConfig lam = toLambdaConfig(lambdaCfg);
        return runStandardUcbToCsv(totalExperiments, cycleNum, totalT, nArms,
                                   ucbC, dir, envParams, lam);
    } catch (const std::exception& ex) {
        std::cerr << "run_standard_ucb_with_lambda failed: " << ex.what()
                  << std::endl;
        return -1;
    } catch (...) {
        std::cerr << "run_standard_ucb_with_lambda failed: unknown error"
                  << std::endl;
        return -1;
    }
}

extern "C" int run_standard_ucb_regenerative_with_lambda(
    int totalExperiments, int cycleNum, int nArms, double ucbC,
    const EnvParams* params, const LambdaConfig* lambdaCfg,
    const char* outputDir) {
    try {
        std::string dir = outputDir ? std::string(outputDir) : "data";
        if (dir.empty()) {
            dir = "data";
        }
        std::filesystem::create_directories(dir);
        Environment::Params envParams = toEnvParams(params);
        Environment::LambdaConfig lam = toLambdaConfig(lambdaCfg);
        return runStandardUcbRegenerativeToCsv(
            totalExperiments, cycleNum, nArms, ucbC, dir, envParams, lam);
    } catch (const std::exception& ex) {
        std::cerr << "run_standard_ucb_regenerative_with_lambda failed: "
                  << ex.what() << std::endl;
        return -1;
    } catch (...) {
        std::cerr
            << "run_standard_ucb_regenerative_with_lambda failed: unknown error"
            << std::endl;
        return -1;
    }
}

extern "C" int get_best_arm() {
    try {
        Environment env;
        return env.bestArm();
    } catch (...) {
        return -1;
    }
}

extern "C" double get_best_arm_value() {
    try {
        Environment env;
        return env.bestArmValue();
    } catch (...) {
        return -1.0;
    }
}

extern "C" int get_real_values(double* buffer, int len) {
    try {
        if (buffer == nullptr || len <= 0) {
            return 0;
        }
        Environment env;
        const std::vector<double>& values = env.realValues();
        const int n = std::min(len, static_cast<int>(values.size()));
        std::memcpy(buffer, values.data(), sizeof(double) * n);
        return n;
    } catch (...) {
        return 0;
    }
}

extern "C" int get_real_values_with_lambda(const EnvParams* params,
                                           const LambdaConfig* lambdaCfg,
                                           double* buffer, int len) {
    try {
        if (buffer == nullptr || len <= 0) {
            return 0;
        }
        Environment::Params envParams = toEnvParams(params);
        Environment::LambdaConfig lam = toLambdaConfig(lambdaCfg);
        Environment env(envParams, lam);
        const std::vector<double>& values = env.realValues();
        const int n = std::min(len, static_cast<int>(values.size()));
        std::memcpy(buffer, values.data(), sizeof(double) * n);
        return n;
    } catch (...) {
        return 0;
    }
}

extern "C" double get_expected_cycle_length(int tau) {
    try {
        Environment env;
        return env.expectedCycleLength(tau);
    } catch (...) {
        return -1.0;
    }
}

extern "C" double get_expected_total_time(int cycleNum, int tau) {
    try {
        Environment env;
        return env.expectedTotalTime(cycleNum, tau);
    } catch (...) {
        return -1.0;
    }
}

extern "C" double get_expected_cycle_length_with_lambda(
    const EnvParams* params, const LambdaConfig* lambdaCfg, int tau) {
    try {
        Environment::Params envParams = toEnvParams(params);
        Environment::LambdaConfig lam = toLambdaConfig(lambdaCfg);
        Environment env(envParams, lam);
        return env.expectedCycleLength(tau);
    } catch (...) {
        return -1.0;
    }
}

extern "C" double get_expected_total_time_with_lambda(
    const EnvParams* params, const LambdaConfig* lambdaCfg, int cycleNum,
    int tau) {
    try {
        Environment::Params envParams = toEnvParams(params);
        Environment::LambdaConfig lam = toLambdaConfig(lambdaCfg);
        Environment env(envParams, lam);
        return env.expectedTotalTime(cycleNum, tau);
    } catch (...) {
        return -1.0;
    }
}
