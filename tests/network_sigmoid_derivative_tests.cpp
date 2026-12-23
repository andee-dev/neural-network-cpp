#include "FeedForwardNetwork.hpp"

#include <cmath>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void expectMatrix(const Matrix& actual, int rows, int cols,
                  std::initializer_list<double> expected)
{
    require(actual.getRows() == rows && actual.getCols() == cols,
            "Derivative must preserve the activation shape");
    require(expected.size() == static_cast<unsigned>(rows * cols), "Invalid fixture");
    auto value = expected.begin();
    for (int row = 0; row < rows; ++row)
        for (int col = 0; col < cols; ++col) {
            const double element = actual.at(row, col);
            require(std::isfinite(element) && std::abs(element - *value++) < 1e-12,
                    "Incorrect sigmoid derivative element");
            require(element >= 0.0 && element <= 0.25,
                    "Sigmoid derivative must lie in [0, 0.25]");
        }
}

// Inputs are activations a = sigmoid(z), not pre-activation values z.
// Expected numbers are hand-calculated from a * (1 - a).
void check(int rows, int cols, std::initializer_list<double> values,
           std::initializer_list<double> expected)
{
    require(values.size() == static_cast<unsigned>(rows * cols), "Invalid fixture");
    FeedForwardNetwork network({2, 1}, 0.1);
    Matrix activations(rows, cols);
    auto value = values.begin();
    for (int row = 0; row < rows; ++row)
        for (int col = 0; col < cols; ++col)
            activations.at(row, col) = *value++;
    {
        // No forward pass should be needed for this elementwise operation.
        Matrix result = network.sigmoidDerivative(activations);
        expectMatrix(result, rows, cols, expected);
        value = values.begin();
        for (int row = 0; row < rows; ++row)
            for (int col = 0; col < cols; ++col)
                require(activations.at(row, col) == *value++, "Input activation changed");
        result.fill(42.0);
    }
    value = values.begin();
    for (int row = 0; row < rows; ++row)
        for (int col = 0; col < cols; ++col)
            require(activations.at(row, col) == *value++,
                    "Mutating or destroying the result changed the input");
    const Matrix repeated = network.sigmoidDerivative(activations);
    expectMatrix(repeated, rows, cols, expected);
}

void testFiniteDifference()
{
    FeedForwardNetwork network({1, 1}, 0.1);
    for (double z : {-5.0, -1.0, 0.0, 1.0, 5.0}) {
        const auto sigmoid = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
        Matrix activation(1, 1);
        activation.at(0, 0) = sigmoid(z);
        const Matrix derivative = network.sigmoidDerivative(activation);
        require(derivative.getRows() == 1 && derivative.getCols() == 1,
                "Incorrect derivative dimensions");
        const double h = 1e-5;
        const double numerical = (sigmoid(z + h) - sigmoid(z - h)) / (2.0 * h);
        require(std::isfinite(derivative.at(0, 0)) &&
                std::abs(derivative.at(0, 0) - numerical) < 1e-9,
                "Derivative disagrees with the numerical sigmoid derivative");
    }
}
}

int main(int argc, char** argv)
{
    try {
        require(argc == 2, "Supply one test case name");
        const std::string name = argv[1];
        if (name == "midpoint") check(1, 1, {0.5}, {0.25});
        else if (name == "endpoints") check(2, 1, {0.0, 1.0}, {0.0, 0.0});
        else if (name == "column_vector")
            check(4, 1, {0.1, 0.2, 0.75, 0.9}, {0.09, 0.16, 0.1875, 0.09});
        else if (name == "row_vector")
            check(1, 3, {0.25, 0.5, 0.75}, {0.1875, 0.25, 0.1875});
        else if (name == "rectangular_matrix")
            check(2, 3, {0.0, 0.2, 0.5, 0.75, 0.9, 1.0},
                        {0.0, 0.16, 0.25, 0.1875, 0.09, 0.0});
        else if (name == "near_saturation")
            check(2, 1, {0.000001, 0.999999}, {0.000000999999, 0.000000999999});
        else if (name == "finite_difference") testFiniteDifference();
        else throw std::runtime_error("Unknown test case");
        std::cout << name << " passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Sigmoid derivative test failed: " << error.what() << '\n';
        return 1;
    }
}
