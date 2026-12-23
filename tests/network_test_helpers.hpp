#pragma once
#include "FeedForwardNetwork.hpp"
#include <cmath>
#include <stdexcept>

namespace network_test {
// Observe a stored delta through db = -rate * delta on an independent copy.
// This checks errors and backward together; fixed parameter-update tests also
// check backward independently against precalculated numbers.
inline Matrix storedDelta(FeedForwardNetwork network, unsigned layer, double rate)
{
    if (rate == 0.0) throw std::runtime_error("Observation requires nonzero rate");
    Matrix before = network.biases().at(layer - 1);
    network.backward(layer);
    for (int r = 0; r < before.getRows(); ++r)
        before.at(r, 0) = (before.at(r, 0) - network.biases().at(layer - 1).at(r, 0)) / rate;
    return before;
}

inline void deterministic(FeedForwardNetwork& network)
{
    auto weights = network.weights();
    auto biases = network.biases();
    for (auto& w : weights) w.fill(0.1);
    for (auto& b : biases) b.fill(0.0);
    network.setWeights(weights);
    network.setBiases(biases);
}

// Construct a target giving the requested output delta. Targets here are
// algebraic fixtures, not classification labels restricted to [0,1].
inline Matrix propagate(FeedForwardNetwork& network, const Matrix& input,
                        const Matrix& incoming, unsigned layer, double rate)
{
    const Matrix output = network.predict(input);
    if (incoming.getRows() != output.getRows() || incoming.getCols() != 1)
        throw std::runtime_error("Invalid propagation fixture");
    Matrix target(output.getRows(), 1);
    for (int r = 0; r < output.getRows(); ++r) {
        const double a = output.at(r, 0);
        target.at(r, 0) = a - incoming.at(r, 0) / (a * (1.0 - a));
    }
    network.outputLayerError(target);
    network.hiddenLayerError(layer);
    return storedDelta(network, layer, rate);
}
}
