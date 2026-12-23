#include "network_test_helpers.hpp"

#include <cmath>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void expectColumn(const Matrix& actual, std::initializer_list<double> expected)
{
    require(actual.getRows() == static_cast<int>(expected.size()), "Incorrect result rows");
    require(actual.getCols() == 1, "Expected a column vector");
    int row = 0;
    for (double value : expected) {
        const double element = actual.at(row++, 0);
        require(std::isfinite(element) && std::abs(element - value) < 1e-12,
                "Incorrect output-layer error element");
    }
}

// Contract: quadratic cost C = 1/2 sum((a - y)^2), sigmoid activation.
// Hence delta_j = (a_j - y_j) * a_j * (1 - a_j).
// Expected values below are hand-calculated, not derived from FeedForwardNetwork code.
void checkError(std::initializer_list<double> outputs,
                std::initializer_list<double> targets,
                std::initializer_list<double> expected)
{
    require(outputs.size() == targets.size(), "Invalid test fixture");
    const int size = static_cast<int>(outputs.size());
    FeedForwardNetwork network({2, static_cast<uint32_t>(size)}, 0.1);
    Matrix output(size, 1), target(size, 1);
    int row = 0;
    for (double value : outputs) output.at(row++, 0) = value;
    row = 0;
    for (double value : targets) target.at(row++, 0) = value;
    Matrix weights(size, 2, 0.0), biases(size, 1);
    for (int r = 0; r < size; ++r) {
        const double a = output.at(r, 0);
        biases.at(r, 0) = a == 0.0 ? -1000.0 : a == 1.0 ? 1000.0 : std::log(a / (1.0 - a));
    }
    network.setWeights({weights});
    network.setBiases({biases});
    Matrix input(2, 1, 0.0);
    network.forward(input);
    network.outputLayerError(target);
    expectColumn(network_test::storedDelta(network, 1, 0.1), expected);
    expectColumn(target, targets);
    network.outputLayerError(target);
    expectColumn(network_test::storedDelta(network, 1, 0.1), expected);
}

void expectInvalidShape(int outputRows, int outputCols, int targetRows, int targetCols)
{
    FeedForwardNetwork network({2, 3}, 0.1);
    Matrix output(outputRows, outputCols), target(targetRows, targetCols);
    output.fill(0.5);
    target.fill(1.0);
    try {
        network.forward(Matrix(2, 1, 0.0));
        network.outputLayerError(target);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected std::invalid_argument for incompatible shapes");
}

void testGradient()
{
    FeedForwardNetwork network({1, 3}, 0.1);
    Matrix output(3, 1), target(3, 1);
    output.at(0, 0) = 0.2; output.at(1, 0) = 0.8; output.at(2, 0) = 0.5;
    target.at(0, 0) = 1.0; target.at(1, 0) = 0.0; target.at(2, 0) = 0.5;

    expectColumn(network.lossGradient(output, target), {-0.8, 0.8, 0.0});
    expectColumn(output, {0.2, 0.8, 0.5});
    expectColumn(target, {1.0, 0.0, 0.5});

    for (const auto& shape : {std::pair{2u, 1u}, std::pair{3u, 2u}}) {
        Matrix mismatched(shape.first, shape.second, 0.0);
        try {
            network.lossGradient(output, mismatched);
        } catch (const std::invalid_argument&) {
            continue;
        }
        throw std::runtime_error("Expected std::invalid_argument for mismatched gradient shapes");
    }
}
}

int main(int argc, char** argv)
{
    try {
        require(argc == 2, "Supply one test case name");
        const std::string name = argv[1];
        if (name == "gradient")
            testGradient();
        else if (name == "single_neuron")
            checkError({0.5}, {1.0}, {-0.125});
        else if (name == "mixed_signs")
            checkError({0.2, 0.8, 0.5}, {1.0, 0.0, 0.25}, {-0.128, 0.128, 0.0625});
        else if (name == "perfect_prediction")
            checkError({0.2, 0.5, 0.8}, {0.2, 0.5, 0.8}, {0.0, 0.0, 0.0});
        else if (name == "saturated_outputs")
            checkError({0.0, 1.0}, {1.0, 0.0}, {0.0, 0.0});
        else if (name == "fractional_targets")
            checkError({0.25, 0.75}, {0.5, 0.5}, {-0.046875, 0.046875});
        else if (name == "near_saturation")
            checkError({0.01, 0.99}, {1.0, 0.0}, {-0.009801, 0.009801});
        else if (name == "no_averaging")
            checkError({0.5, 0.5, 0.5}, {0.0, 0.0, 0.0}, {0.125, 0.125, 0.125});
        else if (name == "mismatched_rows") expectInvalidShape(3, 1, 2, 1);
        else if (name == "mismatched_columns") expectInvalidShape(3, 1, 3, 2);
        else if (name == "row_vectors") expectInvalidShape(1, 3, 1, 3);
        else if (name == "multiple_columns") expectInvalidShape(3, 2, 3, 2);
        else throw std::runtime_error("Unknown test case");
        std::cout << name << " passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error test failed: " << error.what() << '\n';
        return 1;
    }
}
