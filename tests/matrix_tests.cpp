#include "matrix.hpp"
#include "matrix.hpp" // The public header must support repeated inclusion.

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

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

void expectMatrix(const Matrix& matrix, uint32_t rows, uint32_t cols,
                  std::initializer_list<double> values)
{
    require(matrix.getRows() == rows, "Incorrect row count");
    require(matrix.getCols() == cols, "Incorrect column count");
    require(values.size() == static_cast<unsigned>(rows * cols), "Invalid test data");
    auto value = values.begin();
    for (uint32_t row = 0; row < rows; ++row)
        for (uint32_t col = 0; col < cols; ++col)
            require(std::abs(matrix.at(row, col) - *value++) < 1e-12,
                    "Incorrect matrix element");
}

void testAccessAndFill()
{
    Matrix matrix(2, 3);
    matrix.fill(-2.5);
    expectMatrix(matrix, 2, 3, {-2.5, -2.5, -2.5, -2.5, -2.5, -2.5});
    matrix.at(1, 2) = 7;
    const Matrix& view = matrix;
    require(view.at(1, 2) == 7, "Mutable access did not update storage");
    constexpr auto maxIndex = std::numeric_limits<uint32_t>::max();
    for (const auto& index : {std::pair<uint32_t, uint32_t>{maxIndex, 0}, {2, 0}, {0, maxIndex}, {0, 3}}) {
        expectThrow<std::out_of_range>([&] { matrix.at(index.first, index.second); });
        expectThrow<std::out_of_range>([&] { view.at(index.first, index.second); });
    }
}

void testArithmetic()
{
    Matrix a(2, 3), b(2, 3);
    int value = 1;
    for (int row = 0; row < 2; ++row)
        for (int col = 0; col < 3; ++col) a.at(row, col) = value++;
    b.fill(2);
    expectMatrix(a + b, 2, 3, {3, 4, 5, 6, 7, 8});
    expectMatrix(a - b, 2, 3, {-1, 0, 1, 2, 3, 4});
    Matrix product = a;
    product.hadamard(b);
    expectMatrix(product, 2, 3, {2, 4, 6, 8, 10, 12});
    Matrix transposed = a;
    transposed.transpose();
    expectMatrix(transposed, 3, 2, {1, 4, 2, 5, 3, 6});
    transposed.transpose();
    expectMatrix(transposed, 2, 3, {1, 2, 3, 4, 5, 6});
    Matrix right(3, 2);
    value = 7;
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 2; ++col) right.at(row, col) = value++;
    expectMatrix(a * right, 2, 2, {58, 64, 139, 154});
    expectMatrix(a, 2, 3, {1, 2, 3, 4, 5, 6});
    expectMatrix(b, 2, 3, {2, 2, 2, 2, 2, 2});

    for (const auto& shape : {std::pair<int, int>{2, 2}, {3, 3}, {3, 2}}) {
        Matrix mismatch(shape.first, shape.second);
        expectThrow<std::invalid_argument>([&] { a + mismatch; });
        expectThrow<std::invalid_argument>([&] { a - mismatch; });
        expectThrow<std::invalid_argument>([&] { a.hadamard(mismatch); });
        expectMatrix(a, 2, 3, {1, 2, 3, 4, 5, 6});
    }
    expectThrow<std::invalid_argument>([&] { a * b; });
}

void testSignedMatrixArithmetic()
{
    Matrix a(2, 2), b(2, 2), identity(2, 2), zero(2, 2);
    a.at(0, 0) = -1.5; a.at(0, 1) = 2;
    a.at(1, 0) = 0; a.at(1, 1) = 4;
    b.at(0, 0) = 2; b.at(0, 1) = -1;
    b.at(1, 0) = 3; b.at(1, 1) = 0.5;
    identity.fill(0);
    identity.at(0, 0) = identity.at(1, 1) = 1;
    zero.fill(0);
    expectMatrix(a + b, 2, 2, {0.5, 1, 3, 4.5});
    expectMatrix(a - b, 2, 2, {-3.5, 3, -3, 3.5});
    Matrix product = a;
    product.hadamard(b);
    expectMatrix(product, 2, 2, {-3, -2, 0, 2});
    expectMatrix(a * b, 2, 2, {3, 2.5, 12, 2});
    expectMatrix(b * a, 2, 2, {-3, 0, -4.5, 8});
    expectMatrix(a * identity, 2, 2, {-1.5, 2, 0, 4});
    expectMatrix(identity * a, 2, 2, {-1.5, 2, 0, 4});
    expectMatrix(a + zero, 2, 2, {-1.5, 2, 0, 4});
    expectMatrix(a - a, 2, 2, {0, 0, 0, 0});
    expectMatrix(a * zero, 2, 2, {0, 0, 0, 0});
}

void testVectorArithmetic()
{
    // Vectors use the existing Matrix API: N x 1 columns or 1 x N rows.
    Matrix column(3, 1), other(3, 1), row(1, 3);
    column.at(0, 0) = row.at(0, 0) = -2;
    column.at(1, 0) = row.at(0, 1) = 0.5;
    column.at(2, 0) = row.at(0, 2) = 3;
    other.at(0, 0) = 4; other.at(1, 0) = -1; other.at(2, 0) = 2;
    expectMatrix(column + other, 3, 1, {2, -0.5, 5});
    expectMatrix(column - other, 3, 1, {-6, 1.5, 1});
    Matrix columnProduct = column;
    columnProduct.hadamard(other);
    expectMatrix(columnProduct, 3, 1, {-8, -0.5, 6});
    Matrix otherRow = other;
    otherRow.transpose();
    expectMatrix(otherRow, 1, 3, {4, -1, 2});
    expectMatrix(row + otherRow, 1, 3, {2, -0.5, 5});
    expectMatrix(row - otherRow, 1, 3, {-6, 1.5, 1});
    Matrix rowProduct = row;
    rowProduct.hadamard(otherRow);
    expectMatrix(rowProduct, 1, 3, {-8, -0.5, 6});
    expectMatrix(row * other, 1, 1, {-2.5}); // Dot product.
    expectMatrix(column * otherRow, 3, 3,
                 {-8, 2, -4, 2, -0.5, 1, 12, -3, 6}); // Outer product.

    Matrix matrix(2, 3);
    matrix.at(0, 0) = 1; matrix.at(0, 1) = 2; matrix.at(0, 2) = -1;
    matrix.at(1, 0) = 0; matrix.at(1, 1) = -4; matrix.at(1, 2) = 2;
    expectMatrix(matrix * column, 2, 1, {-4, 4});
    Matrix transposed = matrix;
    transposed.transpose();
    expectMatrix(row * transposed, 1, 2, {-4, 4});
    expectMatrix(column, 3, 1, {-2, 0.5, 3});
    expectMatrix(other, 3, 1, {4, -1, 2});
    expectMatrix(row, 1, 3, {-2, 0.5, 3});

    expectThrow<std::invalid_argument>([&] { column + row; });
    expectThrow<std::invalid_argument>([&] { column - row; });
    expectThrow<std::invalid_argument>([&] { column.hadamard(row); });
    expectThrow<std::invalid_argument>([&] { column * other; });
    expectThrow<std::invalid_argument>([&] { row * row; });
    expectThrow<std::invalid_argument>([&] { matrix * row; });
}

void testInPlaceOperations()
{
    Matrix rectangular(2, 3);
    int value = 1;
    for (int row = 0; row < 2; ++row)
        for (int col = 0; col < 3; ++col) rectangular.at(row, col) = value++;
    rectangular.transpose();
    rectangular.at(2, 1) = -6;
    expectMatrix(rectangular, 3, 2, {1, 4, 2, 5, 3, -6});
    Matrix factors(3, 2);
    factors.fill(2);
    rectangular.hadamard(factors);
    expectMatrix(rectangular, 3, 2, {2, 8, 4, 10, 6, -12});
    expectMatrix(factors, 3, 2, {2, 2, 2, 2, 2, 2});
    rectangular.transpose();
    expectMatrix(rectangular, 2, 3, {2, 4, 6, 8, 10, -12});
    rectangular.hadamard(rectangular);
    expectMatrix(rectangular, 2, 3, {4, 16, 36, 64, 100, 144});

    Matrix scalar(1, 1);
    scalar.at(0, 0) = -3;
    scalar.transpose();
    scalar.hadamard(scalar);
    expectMatrix(scalar, 1, 1, {9});
}

void testTransposeMultiply()
{
    Matrix left(3, 2), right(3, 2), column(3, 1);
    const double leftValues[] = {1, 2, 3, 4, 5, 6};
    const double rightValues[] = {7, 8, 9, 10, 11, 12};
    for (uint32_t r = 0; r < 3; ++r) {
        for (uint32_t c = 0; c < 2; ++c) {
            left.at(r, c) = leftValues[r * 2 + c];
            right.at(r, c) = rightValues[r * 2 + c];
        }
        column.at(r, 0) = r + 1;
    }

    expectMatrix(left.transposeMultiply(right), 2, 2, {89, 98, 116, 128});
    expectMatrix(left.transposeMultiply(column), 2, 1, {22, 28});
    expectMatrix(left.transposeMultiply(left), 2, 2, {35, 44, 44, 56});
    expectMatrix(left, 3, 2, {1, 2, 3, 4, 5, 6});
    expectMatrix(right, 3, 2, {7, 8, 9, 10, 11, 12});
    expectMatrix(column, 3, 1, {1, 2, 3});

    Matrix transposedLeft(2, 3), transposedRight(2, 3);
    for (uint32_t r = 0; r < 3; ++r)
        for (uint32_t c = 0; c < 2; ++c) {
            transposedLeft.at(c, r) = left.at(r, c);
            transposedRight.at(c, r) = right.at(r, c);
        }
    transposedLeft.transpose();
    transposedRight.transpose();
    expectMatrix(transposedLeft.transposeMultiply(transposedRight), 2, 2, {89, 98, 116, 128});
    expectMatrix(transposedLeft, 3, 2, {1, 2, 3, 4, 5, 6});
    expectMatrix(transposedRight, 3, 2, {7, 8, 9, 10, 11, 12});

    Matrix mismatch(2, 1, 0.0);
    expectThrow<std::invalid_argument>([&] { left.transposeMultiply(mismatch); });
    Matrix emptyLeft(0, 2), emptyRight(0, 1);
    expectMatrix(emptyLeft.transposeMultiply(emptyRight), 2, 1, {0, 0});
}

void testTransposeAssignment()
{
    Matrix original(2, 3);
    int value = 1;
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 3; ++c) original.at(r, c) = value++;
    original.transpose();
    Matrix copy(original);
    expectMatrix(copy, 3, 2, {1, 4, 2, 5, 3, 6});
    Matrix moved(std::move(copy));
    expectMatrix(moved, 3, 2, {1, 4, 2, 5, 3, 6});
    Matrix assigned(3, 2);
    assigned = original;
    expectMatrix(assigned, 3, 2, {1, 4, 2, 5, 3, 6});
    Matrix moveAssigned(3, 2);
    moveAssigned = std::move(moved);
    expectMatrix(moveAssigned, 3, 2, {1, 4, 2, 5, 3, 6});
    Matrix contiguous(3, 2, 7.0);
    original = contiguous;
    expectMatrix(original, 3, 2, {7, 7, 7, 7, 7, 7});
}

void testPrint()
{
    Matrix matrix(2, 1);
    matrix.at(0, 0) = 1.5;
    matrix.at(1, 0) = -2;
    std::ostringstream output;
    auto* original = std::cout.rdbuf(output.rdbuf());
    try { matrix.print(); }
    catch (...) { std::cout.rdbuf(original); throw; }
    std::cout.rdbuf(original);
    require(output.str() == "1.5 \n-2 \n", "Incorrect printed output");
}
}

int main()
{
    try {
        testAccessAndFill();
        testArithmetic();
        testSignedMatrixArithmetic();
        testVectorArithmetic();
        testInPlaceOperations();
        testTransposeMultiply();
        testTransposeAssignment();
        testPrint();
        std::cout << "All Matrix tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Matrix test failed: " << error.what() << '\n';
        return 1;
    }
}
