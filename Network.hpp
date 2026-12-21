#pragma once

#include <initializer_list>
#include "matrix.hpp"
#include <vector>

class Network
{
public:
    Network(std::initializer_list<uint32_t> layers, double rate);
    ~Network();

    void train(const std::vector<Matrix>& inputs, const std::vector<Matrix>& targets, int epochs);
    Matrix predict(const Matrix& input);

    void forward(const Matrix& input);
    void backward(const uint32_t layer);
    void errors(const Matrix& target);
    void layerErrors(const uint32_t layer);
    Matrix sigmoidDerivative(const Matrix& a);

    const std::vector<Matrix>& weights() const;
    const std::vector<Matrix>& biases() const;

    void setWeights(const std::vector<Matrix>& weights);
    void setBiases(const std::vector<Matrix>& biases);
    
private:   
    double learningRate_;
    std::vector<uint32_t> layers_;
    std::vector<Matrix> weights_;
    std::vector<Matrix> biases_;
    std::vector<Matrix> activations_;
    std::vector<Matrix> weightedInputs_;
    std::vector<Matrix> errors_;
};