#pragma once

#include "matrix.hpp"
#include <vector>
class Network
{
public:
    virtual ~Network() = default;
    
    virtual void train(const std::vector<Matrix>& inputs, const std::vector<Matrix>& targets, int epochs) = 0;
    virtual Matrix predict(const Matrix& input) = 0;

    static std::unique_ptr<Network> createFeedForwardNetwork(std::initializer_list<uint32_t> layers, double rate);
};