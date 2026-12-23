#include "FeedForwardNetwork.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void testShape(std::initializer_list<uint32_t> layers)
{
    FeedForwardNetwork network(layers, 0.1);
    Matrix input(*layers.begin(), 1);
    for (uint32_t row = 0; row < input.getRows(); ++row)
        input.at(row, 0) = (row % 2 == 0 ? 0.75 : -0.25);
    network.forward(input);
}

// With a void return and no activation accessor, this checks only that
// successive valid calls complete; numerical repeatability is not observable.
void testRepeatedCalls()
{
    FeedForwardNetwork network({2, 2, 1}, 0.1);
    Matrix input(2, 1), other(2, 1);
    input.fill(0.25);
    other.fill(-0.75);
    network.forward(input);
    network.forward(other);
    network.forward(input);
}

void testInputUnchanged()
{
    FeedForwardNetwork network({3, 2}, 0.1);
    Matrix input(3, 1);
    input.at(0, 0) = -0.5;
    input.at(1, 0) = 0.0;
    input.at(2, 0) = 1.25;
    network.forward(input);
    require(input.getRows() == 3 && input.getCols() == 1, "Input shape changed");
    require(input.at(0, 0) == -0.5 && input.at(1, 0) == 0.0 && input.at(2, 0) == 1.25,
            "Forward must preserve the input");
}

void testInputLifetime()
{
    FeedForwardNetwork network({2, 2}, 0.1);
    {
        Matrix input(2, 1);
        input.fill(0.5);
        network.forward(input);
        input.fill(-123.0);
    }
    Matrix next(2, 1);
    next.fill(0.25);
    network.forward(next);
    require(next.at(0, 0) == 0.25 && next.at(1, 0) == 0.25,
            "Forward must preserve subsequent inputs");
}

void testInvalidShape(int rows, int cols)
{
    FeedForwardNetwork network({3, 2}, 0.1);
    Matrix input(rows, cols);
    input.fill(0.5);
    try {
        network.forward(input);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected std::invalid_argument for an input other than 3 x 1");
}
}

int main(int argc, char** argv)
{
    try {
        require(argc == 2, "Supply one test case name");
        const std::string name = argv[1];
        if (name == "single_layer") testShape({3, 2});
        else if (name == "expanding") testShape({2, 5});
        else if (name == "contracting") testShape({5, 2});
        else if (name == "deep") testShape({3, 5, 2, 4, 1});
        else if (name == "repeated_calls") testRepeatedCalls();
        else if (name == "input_unchanged") testInputUnchanged();
        else if (name == "input_lifetime") testInputLifetime();
        else if (name == "too_few_rows") testInvalidShape(2, 1);
        else if (name == "too_many_rows") testInvalidShape(4, 1);
        else if (name == "row_vector") testInvalidShape(1, 3);
        else if (name == "multiple_columns") testInvalidShape(3, 2);
        else throw std::runtime_error("Unknown test case");
        std::cout << name << " passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Forward test failed: " << error.what() << '\n';
        return 1;
    }
}
