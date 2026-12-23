#pragma once

#include <initializer_list>
#include "matrix.hpp"
#include <vector>
#include "Network.hpp"

class FeedForwardNetwork : public Network
{
public:
    FeedForwardNetwork(std::initializer_list<uint32_t> layers, double rate);
    ~FeedForwardNetwork();

    void train(const std::vector<Matrix>& inputs, const std::vector<Matrix>& targets, int epochs);
    Matrix predict(const Matrix& input);

    void forward(const Matrix& input);
    double sigmoid(const double z) const;
    void backward(const uint32_t layer);
    void outputLayerError(const Matrix& target);
    void hiddenLayerError(const uint32_t layer);
    Matrix sigmoidDerivative(const Matrix& a);
    Matrix lossGradient(const Matrix& a, const Matrix& y);
    Matrix activationGradient(const Matrix& weights, const Matrix& errors);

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