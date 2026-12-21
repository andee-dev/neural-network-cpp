#pragma once

#include <functional>

class Matrix
{
public:
    Matrix(int rows, int cols);
    Matrix(int rows, int cols, double value);
    Matrix(int rows, int cols, std::function<double()> getValue);
    Matrix(const Matrix& other);
    Matrix(Matrix&& other) noexcept;
    ~Matrix();

    Matrix& operator=(const Matrix& other);
    Matrix& operator=(Matrix&& other) noexcept;

    int getRows() const;
    int getCols() const;
    //double& at(int row, int col);
    //const double& at(int row, int col) const;
    double& at(int row, int col)
    {
        if (row < 0 || row >= rows_ || col < 0 || col >= cols_)
            throw std::out_of_range("Index out of range");
        return data_[row * rowStride_ + col * colStride_];
    }

    const double& at(int row, int col) const
    {
        if (row < 0 || row >= rows_ || col < 0 || col >= cols_)
            throw std::out_of_range("Index out of range");
        return data_[row * rowStride_ + col * colStride_];
    }

    void fill(double value);
    void print() const;
    Matrix operator+(const Matrix& other) const;
    Matrix operator-(const Matrix& other) const;
    Matrix operator*(const Matrix& other) const;

    void operator+=(const Matrix& other);
    void operator-=(const Matrix& other);
    void operator*=(const Matrix& other);

    void hadamard(const Matrix& other);
    void transpose();

private:
    int rows_;
    int cols_;
    int rowStride_;
    int colStride_ = 1;
    double* data_;
};
