#include "network_test_helpers.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void expectColumn(const Matrix& result, int rows)
{
    require(result.getRows() == rows && result.getCols() == 1,
            "Error shape must match the selected hidden layer");
    for (int row = 0; row < rows; ++row)
        require(std::isfinite(result.at(row, 0)), "Layer errors must be finite");
}

void expectNear(double actual, double expected)
{
    require(std::isfinite(actual) && std::isfinite(expected) &&
            std::abs(actual - expected) <= 1e-12 * (1.0 + std::abs(expected)),
            "Incorrect layer error value");
}

template<class Exception, class Operation>
void expectThrow(Operation operation)
{
    try { operation(); }
    catch (const Exception&) { return; }
    throw std::runtime_error("Expected exception was not thrown");
}

// layer is the destination neuron-layer index: input = 0, first hidden = 1.
// Propagation uses weights_[layer] and activations_[layer].
// incoming errors belong to neuron layer + 1.
void testShape(std::initializer_list<uint32_t> layers, uint32_t layer,
               int nextNeurons, int hiddenNeurons)
{
    FeedForwardNetwork network(layers, 0.1);
    network_test::deterministic(network);
    Matrix input(*layers.begin(), 1), incoming(nextNeurons, 1);
    input.fill(0.25);
    incoming.fill(-0.5);
    network.forward(input);
    const Matrix result = network_test::propagate(network, input, incoming, layer, 0.1);
    expectColumn(result, hiddenNeurons);
}

void testAlgebra(const std::string& name)
{
    FeedForwardNetwork network({2, 3, 2}, 0.1);
    network_test::deterministic(network);
    Matrix input(2, 1), a(2, 1), b(2, 1);
    input.fill(0.25);
    a.at(0, 0) = 0.25; a.at(1, 0) = -0.5;
    b.at(0, 0) = -0.75; b.at(1, 0) = 0.125;
    network.forward(input);
    if (name == "zero_errors") {
        a.fill(0.0);
        const Matrix result = network_test::propagate(network, input, a, 1, 0.1);
        expectColumn(result, 3);
        for (int row = 0; row < 3; ++row) expectNear(result.at(row, 0), 0.0);
        return;
    }
    Matrix first = network_test::propagate(network, input, a, 1, 0.1);
    expectColumn(first, 3);
    if (name == "linearity") {
        const Matrix second = network_test::propagate(network, input, b, 1, 0.1);
        const Matrix combined = network_test::propagate(network, input, a + b, 1, 0.1);
        Matrix scaledInput(2, 1);
        scaledInput.at(0, 0) = -0.625;
        scaledInput.at(1, 0) = 1.25;
        const Matrix scaled = network_test::propagate(network, input, scaledInput, 1, 0.1);
        expectColumn(second, 3);
        expectColumn(combined, 3);
        expectColumn(scaled, 3);
        for (int row = 0; row < 3; ++row) {
            expectNear(combined.at(row, 0), first.at(row, 0) + second.at(row, 0));
            expectNear(scaled.at(row, 0), -2.5 * first.at(row, 0));
        }
    } else if (name == "repeatable") {
        const Matrix other = network_test::propagate(network, input, b, 1, 0.1);
        const Matrix repeated = network_test::propagate(network, input, a, 1, 0.1);
        expectColumn(other, 3);
        expectColumn(repeated, 3);
        for (int row = 0; row < 3; ++row)
            expectNear(repeated.at(row, 0), first.at(row, 0));
    } else if (name == "input_preservation") {
        const Matrix expected = first;
        require(a.at(0, 0) == 0.25 && a.at(1, 0) == -0.5,
                "Layer errors changed the incoming delta");
        first.fill(42.0);
        require(a.at(0, 0) == 0.25 && a.at(1, 0) == -0.5,
                "Result storage aliases the incoming delta");
        const Matrix repeated = network_test::propagate(network, input, a, 1, 0.1);
        expectColumn(repeated, 3);
        for (int row = 0; row < 3; ++row)
            expectNear(repeated.at(row, 0), expected.at(row, 0));
    } else throw std::runtime_error("Unknown algebra case");
}

void testInvalidLayer(uint32_t layer)
{
    FeedForwardNetwork network({2, 3, 2}, 0.1);
    Matrix input(2, 1), incoming(2, 1);
    input.fill(0.25);
    incoming.fill(0.5);
    network.forward(input);
    expectThrow<std::out_of_range>([&] { network_test::propagate(network, input, incoming, layer, 0.1); });
}
}

int main(int argc, char** argv)
{
    try {
        require(argc == 2, "Supply one test case name");
        const std::string name = argv[1];
        if (name == "expanding") testShape({2, 5, 2}, 1, 2, 5);
        else if (name == "contracting") testShape({2, 2, 5}, 1, 5, 2);
        else if (name == "deep") testShape({2, 4, 3, 2}, 2, 2, 3);
        else if (name == "single_neuron") testShape({1, 1, 1}, 1, 1, 1);
        else if (name == "zero_errors" || name == "linearity" ||
                 name == "repeatable" || name == "input_preservation") testAlgebra(name);
        else if (name == "no_hidden_layer") {
            FeedForwardNetwork network({2, 2}, 0.1);
            Matrix input(2, 1), incoming(2, 1);
            input.fill(0.25);
            incoming.fill(0.5);
            network.forward(input);
            expectThrow<std::out_of_range>([&] { network_test::propagate(network, input, incoming, 1, 0.1); });
        }
        else if (name == "output_layer") testInvalidLayer(2);
        else if (name == "past_last_layer") testInvalidLayer(3);
        else if (name == "maximum_layer") testInvalidLayer(std::numeric_limits<uint32_t>::max());
        else throw std::runtime_error("Unknown test case");
        std::cout << name << " passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Layer errors test failed: " << error.what() << '\n';
        return 1;
    }
}
