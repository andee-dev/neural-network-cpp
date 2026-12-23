#include "FeedForwardNetwork.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}
}

int main(int argc, char** argv)
{
    FeedForwardNetwork xorModel({2, 2, 1}, 0.1);
    int value = 0;

    std::vector<Matrix> inputs = {
        Matrix(2, 1, [](){ return 0.0; }),
        Matrix(2, 1, [](){ return 1.0; }),
        Matrix(2, 1, [&value](){ ++value; return value%2 ? 1.0 : 0.0; }),
        Matrix(2, 1, [&value](){ ++value; return value%2 ? 0.0 : 1.0; })
    };

    require(inputs[2].at(0, 0) == 1.0 and inputs[2].at(1, 0) == 0.0, "Input 2 is incorrect");
    require(inputs[3].at(0, 0) == 0.0 and inputs[3].at(1, 0) == 1.0, "Input 3 is incorrect");

    std::vector<Matrix> targets = {
        Matrix(1, 1, [](){ return 0.0; }),
        Matrix(1, 1, [](){ return 0.0; }),
        Matrix(1, 1, [](){ return 1.0; }),
        Matrix(1, 1, [](){ return 1.0; })
    };

    xorModel.train(inputs, targets, 10000);

    for (size_t i = 0; i < inputs.size(); ++i) {
        const double prediction = xorModel.predict(inputs[i]).at(0, 0);
        const double target = targets[i].at(0, 0);
        std::cout << "Prediction: " << prediction << ", Target: " << target << std::endl;
        require(std::abs(prediction - target) < 0.1, "XOR prediction is incorrect");
    }
}