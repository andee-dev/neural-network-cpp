#include "FeedForwardNetwork.hpp"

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

template<class Exception, class Operation>
void expectThrow(Operation operation)
{
    try { operation(); }
    catch (const Exception&) { return; }
    throw std::runtime_error("Expected exception was not thrown");
}

// Layer indices include the input layer at index 0. Errors are deltas
// for the specified non-input layer, with one value per neuron.
void testValid(std::initializer_list<uint32_t> layers, uint32_t layer,
               double rate = 0.1, double delta = 0.25)
{
    FeedForwardNetwork network(layers, rate);
    Matrix input(*layers.begin(), 1);
    input.fill(0.5);
    network.forward(input);
    Matrix output = network.predict(input);
    Matrix target = output;
    if (delta != 0.0) target.fill(0.75);
    network.outputLayerError(target);
    for (uint32_t l = static_cast<uint32_t>(layers.size()) - 2; l >= layer; --l)
        network.hiddenLayerError(l);
    const auto beforeWeights = network.weights();
    const auto beforeBiases = network.biases();
    network.backward(layer);
    if (rate == 0.0 || delta == 0.0) {
        for (uint32_t l = 0; l < beforeWeights.size(); ++l) {
            for (int r = 0; r < beforeWeights[l].getRows(); ++r) {
                require(network.biases()[l].at(r, 0) == beforeBiases[l].at(r, 0), "No-op changed bias");
                for (int c = 0; c < beforeWeights[l].getCols(); ++c)
                    require(network.weights()[l].at(r, c) == beforeWeights[l].at(r, c), "No-op changed weight");
            }
        }
    }
    network.forward(input);
    network.outputLayerError(target);
    for (uint32_t l = static_cast<uint32_t>(layers.size()) - 2; l >= layer; --l)
        network.hiddenLayerError(l);
    network.backward(layer);
    require(input.at(0, 0) == 0.5, "Training pass changed the input");
}

void testInvalidLayer(uint32_t layer)
{
    FeedForwardNetwork network({2, 3, 1}, 0.1);
    Matrix input(2, 1), errors(1, 1);
    input.fill(0.5);
    errors.fill(0.25);
    network.forward(input);
    expectThrow<std::out_of_range>([&] { network.backward(layer); });
}


}

int main(int argc, char** argv)
{
    try {
        require(argc == 2, "Supply one test case name");
        const std::string name = argv[1];
        if (name == "single_layer") testValid({2, 3}, 1);
        else if (name == "output_layer") testValid({2, 3, 1}, 2);
        else if (name == "hidden_layer") testValid({2, 3, 1}, 1);
        else if (name == "contracting") testValid({5, 2}, 1);
        else if (name == "zero_errors") testValid({2, 3}, 1, 0.1, 0.0);
        else if (name == "zero_rate") testValid({2, 3}, 1, 0.0);
        else if (name == "input_layer") testInvalidLayer(0);
        else if (name == "past_last_layer") testInvalidLayer(3);
        else if (name == "maximum_layer") testInvalidLayer(std::numeric_limits<uint32_t>::max());
        else throw std::runtime_error("Unknown test case");
        std::cout << name << " passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Backward test failed: " << error.what() << '\n';
        return 1;
    }
}
