#pragma once

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <memory>

class Matrix
{
public:
    Matrix(uint32_t rows, uint32_t cols);
    Matrix(uint32_t rows, uint32_t cols, double value);
    Matrix(uint32_t rows, uint32_t cols, std::function<double()> getValue);
    Matrix(const Matrix& other);
    Matrix(Matrix&& other) noexcept;
    ~Matrix();

    Matrix& operator=(const Matrix& other);
    Matrix& operator=(Matrix&& other) noexcept;

    uint32_t getRows() const;
    uint32_t getCols() const;

    double& at(uint32_t row, uint32_t col)
    {
        if (row >= rows_ || col >= cols_)
            throw std::out_of_range("Index out of range");
        return data_[row * rowStride_ + col * colStride_];
    }

    const double& at(uint32_t row, uint32_t col) const
    {
        if (row >= rows_ || col >= cols_)
            throw std::out_of_range("Index out of range");
        return data_[row * rowStride_ + col * colStride_];
    }

    void fill(double value);
    void print() const;
    Matrix operator+(const Matrix& other) const;
    Matrix operator-(const Matrix& other) const;
    Matrix operator*(const Matrix& other) const;
    Matrix transposeMultiply(const Matrix& other) const;

    void operator+=(const Matrix& other);
    void operator-=(const Matrix& other);
    void operator*=(const Matrix& other);

    void hadamard(const Matrix& other);
    void transpose();

private:
    uint32_t rows_;
    uint32_t cols_;
    uint32_t rowStride_;
    uint32_t colStride_ = 1;
    std::unique_ptr<double[]> data_;
};
