#include "FeedForwardNetwork.hpp"
#include <cmath>
#include <stdexcept>
#include <random>
#include <iostream>
#include "scope_exit.hpp"

std::random_device rd;
std::mt19937 gen(rd());

FeedForwardNetwork::FeedForwardNetwork(std::initializer_list<uint32_t> layers, double rate)
{
    if(rate < 0)
        throw std::invalid_argument("Learning rate must be positive");

    if(layers.size() < 2)
        throw std::invalid_argument("FeedForwardNetwork must have at least input and output layers");

    for(auto layer : layers)
        if(layer == 0 or layer > 10000)
            throw std::invalid_argument("Layer size must be positive and reasonable");

    layers_ = layers;
    learningRate_ = rate;

    auto it = layers.begin();
    uint32_t inputs = *it++;
    activations_.push_back(Matrix(inputs, 1));
    errors_.push_back(Matrix(inputs, 1));
    for(; it != layers.end(); ++it)
    {
        uint32_t outputs = *it;
        const auto getValue = [inputs]() 
        { 
            const auto expectedValue = 0;
            const auto standardDeviation = 1.0 / std::sqrt(inputs);
            std::normal_distribution<double> dist(expectedValue, standardDeviation);
            return dist(gen); 
        };
        weights_.push_back(Matrix(outputs, inputs, getValue));
        biases_.push_back(Matrix(outputs, 1, getValue));
        activations_.push_back(Matrix(outputs, 1));
        weightedInputs_.push_back(Matrix(outputs, 1, 0.0));
        errors_.push_back(Matrix(outputs, 1));
        inputs = outputs;
    }
}

FeedForwardNetwork::~FeedForwardNetwork()
{
}

void FeedForwardNetwork::train(const std::vector<Matrix>& inputs, const std::vector<Matrix>& targets, int epochs)
{
    if(inputs.empty() || targets.empty())
        throw std::invalid_argument("Inputs and targets cannot be empty");
    if(inputs.size() != targets.size())
        throw std::invalid_argument("Inputs and targets must have the same number of samples");
    for(const auto& input : inputs)
        if(input.getRows() != layers_[0] || input.getCols() != 1)
            throw std::invalid_argument("Input size does not match network input layer");
    for(const auto& target : targets)
        if(target.getRows() != layers_.back() || target.getCols() != 1)
            throw std::invalid_argument("Target size does not match network output layer");
    if(epochs < 0)
        throw std::invalid_argument("Number of epochs must be positive");

    for(int epoch = 0; epoch < epochs; ++epoch)
    {
        std::cout << "Epoch " << epoch + 1 << "/" << epochs << "\n";
        for(int i = 0; i < inputs.size(); ++i)
        {
            forward(inputs[i]);
            this->outputLayerError(targets[i]);
            for (auto l = layers_.size() - 1; l > 0; --l)
            {
                if (l > 1)
                {
                    hiddenLayerError(l - 1);
                    backward(l);
                }
                else
                {
                    backward(l);
                }
            }
        }
    }
}

Matrix FeedForwardNetwork::predict(const Matrix& input)
{
    forward(input);
    return activations_.back();
}

void FeedForwardNetwork::forward(const Matrix& input)
{
    if(input.getRows() != layers_[0] or input.getCols() != 1)
        throw std::invalid_argument("Input size does not match network input layer");

    activations_[0] = input;

    for(int l = 0; l < layers_.size()-1; ++l)
    {
        for(int i = 0; i < layers_[l+1]; ++i)
        {
            weightedInputs_[l].at(i, 0) = 0.0;
            for(int j = 0; j < layers_[l]; ++j)
            {
                const auto activation = activations_[l].at(j, 0);
                const auto weight = weights_[l].at(i, j);
                weightedInputs_[l].at(i, 0) += activation * weight;
            }
            weightedInputs_[l].at(i, 0) += biases_[l].at(i, 0);
            activations_[l+1].at(i, 0) = sigmoid(weightedInputs_[l].at(i, 0));
        }
    }
}

double FeedForwardNetwork::sigmoid(const double z) const {
   return 1.0 / (1.0 + std::exp(-z));
}

void FeedForwardNetwork::backward(const uint32_t layer)
{
    if(layer >= layers_.size() or layer == 0)
        throw std::out_of_range("Layer index out of range for backward");

    const Matrix& errors = errors_[layer];

    if(errors.getRows() != layers_[layer] or errors.getCols() != 1)
        throw std::invalid_argument("Error matrix size does not match the layer size"); 

    for(int j = 0;  j < layers_[layer]; ++j)
    {
        for(int k = 0; k < layers_[layer-1]; ++k)
        {
            const double deltaWeight = learningRate_ * errors.at(j, 0) * activations_[layer-1].at(k, 0);
            weights_[layer-1].at(j, k) -= deltaWeight;
        }
        const double deltaBias = learningRate_ * errors.at(j, 0);
        biases_[layer-1].at(j, 0) -= deltaBias;
    }
}

void FeedForwardNetwork::outputLayerError(const Matrix& target)
{
    const Matrix& output = activations_.back();

    if(output.getRows() != target.getRows() || output.getCols() != 1 || target.getCols() != 1)
        throw std::invalid_argument("Output and target size do not match");

    auto delta = lossGradient(output, target);
    delta.hadamard(sigmoidDerivative(output));
    errors_.back() = std::move(delta);
}

Matrix FeedForwardNetwork::lossGradient(const Matrix& a, const Matrix& y)
{
    Matrix grad = a;
    grad -= y;
    return grad;
}

Matrix FeedForwardNetwork::sigmoidDerivative(const Matrix& a)
{
    auto copy = a;
    copy.hadamard(Matrix(a.getRows(), a.getCols(), 1) - a);
    return copy;
}

void FeedForwardNetwork::hiddenLayerError(const uint32_t layer)
{
    if(layer >= layers_.size() - 1)
        throw std::out_of_range("Layer index out of range for hiddenLayerError");

    if(weights_.size() <= layer)
        throw std::out_of_range("Weights for the next layer are not available");

    if(activations_.size() <= layer)
        throw std::out_of_range("Activations for the next layer are not available");

    
    auto delta = activationGradient(weights_[layer], errors_[layer+1]);
    delta.hadamard(sigmoidDerivative(activations_[layer]));
    errors_[layer] = std::move(delta);
}

Matrix FeedForwardNetwork::activationGradient(const Matrix& weights, const Matrix& errors) {
    return weights.transposeMultiply(errors);
}

const std::vector<Matrix>& FeedForwardNetwork::weights() const
{
    return weights_;
}

const std::vector<Matrix>& FeedForwardNetwork::biases() const
{
    return biases_;
}

// Set deterministic parameters for testing
void FeedForwardNetwork::setWeights(const std::vector<Matrix>& weights)
{
    weights_ = weights;
}

void FeedForwardNetwork::setBiases(const std::vector<Matrix>& biases)
{
    biases_ = biases;
}

std::unique_ptr<Network> Network::createFeedForwardNetwork(
    std::initializer_list<uint32_t> layers, double rate)
{
    return std::make_unique<FeedForwardNetwork>(layers, rate);
}
