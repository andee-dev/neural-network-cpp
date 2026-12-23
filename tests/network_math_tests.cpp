#include "network_test_helpers.hpp"

#include <cmath>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
Matrix matrix(int rows, int cols, std::initializer_list<double> values)
{
    if (values.size() != static_cast<unsigned>(rows * cols))
        throw std::runtime_error("Invalid fixture");
    Matrix result(rows, cols);
    auto value = values.begin();
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) result.at(r, c) = *value++;
    return result;
}

void near(double actual, double expected, const std::string& label)
{
    if (!std::isfinite(actual) || std::abs(actual - expected) > 1e-12)
        throw std::runtime_error(label + ": expected " + std::to_string(expected) +
                                 ", got " + std::to_string(actual));
}

double quadraticLoss(const Matrix& output, const Matrix& target)
{
    if (output.getRows() != target.getRows() || output.getCols() != 1 || target.getCols() != 1)
        throw std::runtime_error("Invalid loss fixture dimensions");
    double sum = 0.0;
    for (int r = 0; r < output.getRows(); ++r) {
        const double difference = output.at(r, 0) - target.at(r, 0);
        sum += difference * difference;
    }
    return 0.5 * sum;
}

void expect(const Matrix& actual, const Matrix& expected, const std::string& label)
{
    if (actual.getRows() != expected.getRows() || actual.getCols() != expected.getCols())
        throw std::runtime_error(label + ": incorrect shape");
    for (int r = 0; r < expected.getRows(); ++r)
        for (int c = 0; c < expected.getCols(); ++c)
            near(actual.at(r, c), expected.at(r, c),
                 label + "[" + std::to_string(r) + "," + std::to_string(c) + "]");
}

// All expectations are fixed constants, calculated independently of FeedForwardNetwork.
// x=(0.5,-0.25); z_hidden=(0,0); a_hidden=(0.5,0.5);
// z_output=(0,0); a_output=(0.5,0.5); y=(1,0); C=0.25.
// delta_output=(-0.125,0.125).
// W_output^T delta_output=(-0.125,0.125).
// delta_hidden=(-0.03125,0.03125).
FeedForwardNetwork fixture(double rate = 0.2)
{
    FeedForwardNetwork network({2, 2, 2}, rate);
    network.setWeights({matrix(2, 2, {0.2, 0.4, 0.6, 1.2}),
                        matrix(2, 2, {0.4, -0.4, -0.6, 0.6})});
    network.setBiases({matrix(2, 1, {0, 0}), matrix(2, 1, {0, 0})});
    return network;
}

void expectParameters(const FeedForwardNetwork& network, bool hiddenUpdated, bool outputUpdated)
{
    if (network.weights().size() != 2 || network.biases().size() != 2)
        throw std::runtime_error("Incorrect parameter counts");
    expect(network.weights()[0], hiddenUpdated
        ? matrix(2, 2, {0.203125, 0.3984375, 0.596875, 1.2015625})
        : matrix(2, 2, {0.2, 0.4, 0.6, 1.2}), "hidden weights");
    expect(network.biases()[0], hiddenUpdated
        ? matrix(2, 1, {0.00625, -0.00625}) : matrix(2, 1, {0, 0}), "hidden biases");
    expect(network.weights()[1], outputUpdated
        ? matrix(2, 2, {0.4125, -0.3875, -0.6125, 0.5875})
        : matrix(2, 2, {0.4, -0.4, -0.6, 0.6}), "output weights");
    expect(network.biases()[1], outputUpdated
        ? matrix(2, 1, {0.025, -0.025}) : matrix(2, 1, {0, 0}), "output biases");
}

void testNonzeroBias(bool costOnly)
{
    FeedForwardNetwork network({2, 2}, 0.2);
    network.setWeights({matrix(2, 2, {0.4, -0.2, 0.1, 0.3})});
    network.setBiases({matrix(2, 1, {0.2, -0.1})});
    const Matrix input = matrix(2, 1, {1, 2});
    // W*x+b=(0.2,0.6). Each bias is added exactly once.
    if (costOnly)
        near(quadraticLoss(network.predict(input), matrix(2, 1, {1, 0})), 0.3097607478724001, "quadratic cost");
    else
        expect(network.predict(input), matrix(2, 1, {0.549833997312478, 0.6456563062257954}),
               "prediction with nonzero biases");
    expect(network.weights()[0], matrix(2, 2, {0.4, -0.2, 0.1, 0.3}), "unchanged weights");
    expect(network.biases()[0], matrix(2, 1, {0.2, -0.1}), "unchanged biases");
}

void testCase(const std::string& name)
{
    if (name == "forward_nonzero_bias") { testNonzeroBias(false); return; }
    if (name == "cost_nonzero_bias") { testNonzeroBias(true); return; }
    FeedForwardNetwork network = fixture(name == "zero_rate" ? 0.0 : 0.2);
    const Matrix input = matrix(2, 1, {0.5, -0.25});
    const Matrix target = matrix(2, 1, {1, 0});
    const Matrix delta = matrix(2, 1, {-0.125, 0.125});
    if (name == "forward_multilayer") {
        expect(network.predict(input), matrix(2, 1, {0.5, 0.5}), "multilayer prediction");
        expectParameters(network, false, false);
    } else if (name == "cost_multilayer") {
        near(quadraticLoss(network.predict(input), target), 0.25, "sum of two half-squared errors");
        near(quadraticLoss(network.predict(input), matrix(2, 1, {0.5, 0.5})), 0.0, "perfect prediction cost");
        expectParameters(network, false, false);
    } else if (name == "output_errors") {
        network.forward(input);
        network.outputLayerError(target);
        expect(network_test::storedDelta(network, 2, 0.2), delta, "output delta");
    } else if (name == "hidden_errors") {
        network.forward(input);
        // This API call uses mathematical neuron-layer index 1 for the hidden
        // layer: weights_[1] connects it to the output layer.
        network.outputLayerError(target);
        network.hiddenLayerError(1);
        expect(network_test::storedDelta(network, 1, 0.2), matrix(2, 1, {-0.03125, 0.03125}), "hidden delta");
        expectParameters(network, false, false);
    } else if (name == "backward_output") {
        network.forward(input);
        network.outputLayerError(target);
        network.backward(2);
        expectParameters(network, false, true);
    } else if (name == "backward_hidden") {
        network.forward(input);
        network.outputLayerError(target);
        network.hiddenLayerError(1);
        network.backward(1);
        expectParameters(network, true, false);
    } else if (name == "train_one_step" || name == "zero_rate" || name == "zero_epochs") {
        network.train({input}, {target}, name == "zero_epochs" ? 0 : 1);
        const bool updated = name == "train_one_step";
        expectParameters(network, updated, updated);
        if (updated) {
            expect(network.predict(input), matrix(2, 1, {0.5097839049133281, 0.4900110982922286}),
                   "prediction after SGD step");
            near(quadraticLoss(network.predict(input), target), 0.2402113481657905, "cost after SGD step");
        }
    } else throw std::runtime_error("Unknown math test");
}
}

int main(int argc, char** argv)
{
    try {
        if (argc != 2) throw std::runtime_error("Supply one test case name");
        testCase(argv[1]);
        std::cout << argv[1] << " passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Math test failed: " << error.what() << '\n';
        return 1;
    }
}
