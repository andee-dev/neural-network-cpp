#include "FeedForwardNetwork.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

double prediction(FeedForwardNetwork& network, const Matrix& input)
{
    const Matrix result = network.predict(input);
    require(result.getRows() == 1 && result.getCols() == 1,
            "Prediction must match the output layer");
    const double value = result.at(0, 0);
    require(std::isfinite(value) && value >= 0.0 && value <= 1.0,
            "Expected a finite sigmoid prediction");
    return value;
}

std::vector<Matrix> samples(int rows, int cols, double value, int count = 1)
{
    std::vector<Matrix> result;
    result.reserve(count);
    for (int i = 0; i < count; ++i) {
        result.emplace_back(rows, cols);
        result.back().fill(value);
    }
    return result;
}

void testLearning(double target)
{
    FeedForwardNetwork network({1, 1}, 1.0);
    auto inputs = samples(1, 1, 0.5);
    auto targets = samples(1, 1, target);
    const double before = prediction(network, inputs[0]);
    network.train(inputs, targets, 400);
    const double after = prediction(network, inputs[0]);
    require(std::abs(after - target) < std::abs(before - target),
            "Training must reduce loss on a single repeated sample");
    require(std::abs(after - target) < 0.1,
            "A single sigmoid neuron should learn a constant target");
}

void testNoUpdate(bool zeroRate)
{
    FeedForwardNetwork network({2, 3, 1}, zeroRate ? 0.0 : 0.5);
    auto inputs = samples(2, 1, 0.25, 2);
    auto targets = samples(1, 1, 1.0, 2);
    const double before = prediction(network, inputs[0]);
    network.train(inputs, targets, zeroRate ? 5 : 0);
    require(std::abs(prediction(network, inputs[0]) - before) < 1e-12,
            "Zero epochs or zero learning rate must preserve predictions");
}

void testPreservation()
{
    FeedForwardNetwork network({2, 3, 1}, 0.5);
    auto inputs = samples(2, 1, 0.25, 2);
    auto targets = samples(1, 1, 0.75, 2);
    inputs[1].fill(-0.5);
    targets[1].fill(0.125);
    network.train(inputs, targets, 3);
    require(inputs.size() == 2 && targets.size() == 2, "Training changed dataset sizes");
    for (int i = 0; i < 2; ++i) {
        require(inputs[i].getRows() == 2 && inputs[i].getCols() == 1 &&
                targets[i].getRows() == 1 && targets[i].getCols() == 1,
                "Training changed sample dimensions");
        for (int row = 0; row < 2; ++row)
            require(inputs[i].at(row, 0) == (i == 0 ? 0.25 : -0.5),
                    "Training changed an input value");
        require(targets[i].at(0, 0) == (i == 0 ? 0.75 : 0.125),
                "Training changed a target value");
    }
}

void testSplitEpochs()
{
    FeedForwardNetwork network({1, 1}, 0.5);
    FeedForwardNetwork split = network;
    auto inputs = samples(1, 1, 0.5);
    auto targets = samples(1, 1, 0.0);
    // A single sample removes any dependence on shuffling or batch order.
    network.train(inputs, targets, 10);
    split.train(inputs, targets, 4);
    split.train(inputs, targets, 6);
    require(std::abs(prediction(network, inputs[0]) - prediction(split, inputs[0])) < 1e-12,
            "Repeated train calls must continue from the current parameters");
}

void testInvalid(const std::string& name)
{
    FeedForwardNetwork network({2, 3, 1}, 0.5);
    auto inputs = samples(2, 1, 0.5);
    auto targets = samples(1, 1, 1.0);
    int epochs = 1;
    if (name == "negative_epochs") epochs = -1;
    else if (name == "empty_dataset") { inputs.clear(); targets.clear(); }
    else if (name == "missing_target") targets.clear();
    else if (name == "extra_target") targets = samples(1, 1, 1.0, 2);
    else if (name == "input_rows") inputs = samples(3, 1, 0.5);
    else if (name == "input_columns") inputs = samples(2, 2, 0.5);
    else if (name == "target_rows") targets = samples(2, 1, 1.0);
    else if (name == "target_columns") targets = samples(1, 2, 1.0);
    else if (name == "later_invalid_sample") {
        inputs.emplace_back(3, 1);
        inputs.back().fill(0.5);
        targets = samples(1, 1, 1.0, 2);
    } else throw std::runtime_error("Unknown test case");
    try { network.train(inputs, targets, epochs); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Expected std::invalid_argument for invalid training data or epochs");
}
}

int main(int argc, char** argv)
{
    try {
        require(argc == 2, "Supply one test case name");
        const std::string name = argv[1];
        if (name == "learn_zero") testLearning(0.0);
        else if (name == "learn_one") testLearning(1.0);
        else if (name == "zero_epochs") testNoUpdate(false);
        else if (name == "zero_rate") testNoUpdate(true);
        else if (name == "input_preservation") testPreservation();
        else if (name == "split_epochs") testSplitEpochs();
        else testInvalid(name);
        std::cout << name << " passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Train test failed: " << error.what() << '\n';
        return 1;
    }
}
