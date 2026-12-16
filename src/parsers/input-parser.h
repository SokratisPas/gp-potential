#pragma once

#include <iostream>
#include <string>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <map>
#include <cmath>
#include <optional>
#include <stdexcept>

struct GPConfig {
    int popSize = 100;
    int gens = 50;
    int initialIndMaxDepth = 5;
    int tournamentSize = 3;
    double mutationProb = 0.2;
    double tournSelProbability = 0.7;
    double constMin = -10.0;
    double constMax = 10.0;
    std::optional<int> NdataSample = 50;
    std::optional<int> lastNdata = 100;
    double cutoffIn = 3.0;
    double cutoffOut = 5.0;
    int NlocalInds = 2;
    int NgensToSendInds = 10;
    int NgensToMigration = 20;
    int Nmigrants = 2;
    int NgensToUpd_LHOF = 20;
    double sizePenaltyWeight = 0.025;
    double energyLossWeight = 0.5;
    double forceLossWeight = 0.5;
    std::string dataPath = "src/data/W-Mo/trainset.xyz";
    std::filesystem::path outputDir = "run/output";
};

std::string trim(const std::string& text)
{
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos)
        return "";

    const auto last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

std::map<std::string, std::string> parseConfigFile(const std::filesystem::path& path)
{
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("Failed to open config file: " + path.string());

    std::map<std::string, std::string> values;
    std::string line;
    int lineNumber = 0;

    while (std::getline(file, line))
    {
        ++lineNumber;
        const std::string trimmed = trim(line);
        if (trimmed.empty() || trimmed[0] == '#')
            continue;

        const auto pos = trimmed.find('=');
        if (pos == std::string::npos)
            throw std::runtime_error("Invalid config line " + std::to_string(lineNumber) + ": " + line);

        const std::string key = trim(trimmed.substr(0, pos));
        const std::string value = trim(trimmed.substr(pos + 1));
        if (key.empty())
            throw std::runtime_error("Empty config key on line " + std::to_string(lineNumber));

        values[key] = value;
    }

    return values;
}

std::string requireValue(const std::map<std::string, std::string>& values, const std::string& key)
{
    const auto it = values.find(key);
    if (it == values.end())
        throw std::runtime_error("Missing config key: " + key);
    return it->second;
}

int parseInt(const std::map<std::string, std::string>& values, const std::string& key)
{
    std::stringstream ss(requireValue(values, key));
    int value = 0;
    ss >> value;
    if (!ss || !ss.eof())
        throw std::runtime_error("Invalid integer value for " + key);
    return value;
}

std::optional<int> parseDataCount(const std::map<std::string, std::string>& values, const std::string& key)
{
    if (requireValue(values, key) == "ALL")
        return std::nullopt;
    return parseInt(values, key);
}

double parseDouble(const std::map<std::string, std::string>& values, const std::string& key)
{
    std::stringstream ss(requireValue(values, key));
    double value = 0.0;
    ss >> value;
    if (!ss || !ss.eof())
        throw std::runtime_error("Invalid number value for " + key);
    return value;
}

GPConfig loadConfig(const std::filesystem::path& configPath)
{
    const auto values = parseConfigFile(configPath);
    GPConfig config;
    const std::filesystem::path configDirectory =
        std::filesystem::absolute(configPath).parent_path();

    config.popSize = parseInt(values, "pop_size");
    config.gens = parseInt(values, "gens");
    config.initialIndMaxDepth = parseInt(values, "initial_ind_max_depth");
    config.tournamentSize = parseInt(values, "tournament_size");
    config.mutationProb = parseDouble(values, "mutation_prob");
    config.tournSelProbability = parseDouble(values, "tournSelProbability");
    config.constMin = parseDouble(values, "const_min");
    config.constMax = parseDouble(values, "const_max");
    config.NdataSample = parseDataCount(values, "ndata_sample");
    config.lastNdata = parseDataCount(values, "last_n_data");
    config.cutoffIn = parseDouble(values, "cutoffIn");
    config.cutoffOut = parseDouble(values, "cutoffOut");
    config.NlocalInds = parseInt(values, "n_local_inds");
    config.NgensToSendInds = parseInt(values, "ngens_to_send_inds");
    config.NgensToMigration = parseInt(values, "ngens_to_migration");
    config.Nmigrants = parseInt(values, "n_migrants");
    config.NgensToUpd_LHOF = parseInt(values, "NgensToUpd_LHOF");
    config.sizePenaltyWeight = parseDouble(values, "sizePenaltyWeight");
    if (values.count("energyLossWeight") != 0)
        config.energyLossWeight = parseDouble(values, "energyLossWeight");
    if (values.count("forceLossWeight") != 0)
        config.forceLossWeight = parseDouble(values, "forceLossWeight");
    std::filesystem::path dataPath = requireValue(values, "data_path");
    if (dataPath.is_relative())
        dataPath = configDirectory / dataPath;
    config.dataPath = dataPath.lexically_normal().string();

    if (!std::isfinite(config.energyLossWeight) || config.energyLossWeight < 0.0)
        throw std::runtime_error("energyLossWeight must be finite and nonnegative.");
    if (!std::isfinite(config.forceLossWeight) || config.forceLossWeight < 0.0)
        throw std::runtime_error("forceLossWeight must be finite and nonnegative.");

    if (!std::isfinite(config.cutoffIn) ||
        !std::isfinite(config.cutoffOut) ||
        config.cutoffIn < 0.0 ||
        config.cutoffOut <= config.cutoffIn)
    {
        throw std::runtime_error(
            "cutoffIn must be nonnegative and cutoffOut must be greater than cutoffIn."
        );
    }

    if (values.count("output_dir") != 0)
    {
        config.outputDir = values.at("output_dir");
        if (config.outputDir.is_relative())
            config.outputDir = configDirectory / config.outputDir;
        config.outputDir = config.outputDir.lexically_normal();
    }

    return config;
}

void printUsage(const char* programName)
{
    std::cout << "Usage: " << programName << " [--input path] \n"
        << "Defaults:\n"
        << "  --input runs/example-run/input.txt\n"
        << "For questions, please contact spastelas@gmail.com.\n";
}