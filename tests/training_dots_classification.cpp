#include "FeedForwardNetwork.hpp"

#include <cmath>
#include <numbers>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <random>

namespace {
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

double curve(double x)
{
    return 50.0 * (std::sin(2.0 * std::numbers::pi * x / 100.0) + 1.0
);
}

std::random_device rd;
std::mt19937 gen(rd());
}

int main(int argc, char** argv)
{
    std::vector<Matrix> inputs;
    std::vector<Matrix> targets;

    std::uniform_real_distribution<double> dist(0.0, 100.0);

    for (int i = 0; i < 1000; ++i)
    {
        double x = dist(gen);
        double y = dist(gen);
        double curveY = curve(x);

        auto input = Matrix(2, 1);
        input.at(0, 0) = x / 100.0;
        input.at(1, 0) = y / 100.0;
        inputs.emplace_back(input);
        targets.emplace_back(Matrix(1, 1, y>curveY ? 1.0 : 0.0));
    }

    FeedForwardNetwork curveModel({2, 100, 100, 1}, 0.1);
    curveModel.train(inputs, targets, 1000);

    int correct = 0;
    for (size_t i = 0; i < 100; ++i) {
        double x = dist(gen);
        double y = dist(gen);
        double curveY = curve(x);

        auto input = Matrix(2, 1);
        input.at(0, 0) = x / 100.0;
        input.at(1, 0) = y / 100.0;
        double prediction = curveModel.predict(input).at(0, 0);
        double target = y > curveY ? 1.0 : 0.0;
        if(std::abs(prediction - target) < 0.5)
            ++correct;
        //#require(std::abs(prediction - target) < 0.5, "Curve prediction is incorrect");
    }
    std::cout << "Correct predictions: " << correct << "/100\n";
}