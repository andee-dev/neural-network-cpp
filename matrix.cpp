#include "matrix.hpp"
#include <stdexcept>
#include <iostream>
#include <utility>

Matrix::Matrix(int rows, int cols)
    : rows_(rows), cols_(cols), rowStride_(cols), data_(new double[rows * cols])
{
}

Matrix::Matrix(int rows, int cols, double value)
    : rows_(rows), cols_(cols), rowStride_(cols), data_(new double[rows * cols])
{
    for (int i = 0; i < rows * cols; ++i)
        data_[i] = value;
}

Matrix::Matrix(int rows, int cols, std::function<double()> getValue)
    : rows_(rows), cols_(cols), rowStride_(cols), data_(new double[rows * cols])
{
    for (int i = 0; i < rows * cols; ++i)
        data_[i] = getValue();
}

Matrix::Matrix(const Matrix& other)
    : rows_(other.rows_), cols_(other.cols_), rowStride_(other.rowStride_), colStride_(other.colStride_), data_(new double[other.rows_ * other.cols_])
{
    for (int i = 0; i < rows_ * cols_; ++i)
        data_[i] = other.data_[i];
}
Matrix::Matrix(Matrix&& other) noexcept
    : rows_(other.rows_), cols_(other.cols_), rowStride_(other.rowStride_), colStride_(other.colStride_), data_(other.data_)
{
    other.data_ = nullptr;
}

Matrix& Matrix::operator=(const Matrix& other)
{
    if (this == &other)
        return *this;
    if(rows_ != other.rows_ || cols_ != other.cols_)
    {
        delete[] data_;
        rows_ = other.rows_;
        cols_ = other.cols_;
        data_ = new double[rows_ * cols_];
    }

    rowStride_ = other.rowStride_;
    colStride_ = other.colStride_;
   
    for (int i = 0; i < rows_ * cols_; ++i)
        data_[i] = other.data_[i];
    return *this;
}

Matrix& Matrix::operator=(Matrix&& other) noexcept
{
    if (this == &other)
        return *this;
    delete[] data_;
    rows_ = other.rows_;
    cols_ = other.cols_;
    rowStride_ = other.rowStride_;
    colStride_ = other.colStride_;
    data_ = other.data_;
    other.data_ = nullptr;
    return *this;
}

Matrix::~Matrix()
{
    delete[] data_;
}

int Matrix::getRows() const
{
    return rows_;
}

int Matrix::getCols() const
{
    return cols_;
}

void Matrix::fill(double value)
{
    for (int i = 0; i < rows_ * cols_; ++i)
        data_[i] = value;
}   

void Matrix::print() const
{
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < cols_; ++j) {
            std::cout << at(i, j) << " ";
        }
        std::cout << std::endl;
    }
}   

Matrix Matrix::operator+(const Matrix& other) const
{
    if (rows_ != other.rows_ || cols_ != other.cols_)
        throw std::invalid_argument("Matrix dimensions must match for addition");
    Matrix result(rows_, cols_);
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < cols_; ++j) {
            result.at(i, j) = at(i, j) + other.at(i, j);
        }
    }
    return result;
}
Matrix Matrix::operator-(const Matrix& other) const
{
    if (rows_ != other.rows_ || cols_ != other.cols_)
        throw std::invalid_argument("Matrix dimensions must match for subtraction");
    Matrix result(rows_, cols_);
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < cols_; ++j) {
            result.at(i, j) = at(i, j) - other.at(i, j);
        }
    }
    return result;
}

Matrix Matrix::operator*(const Matrix& other) const
{
    if (cols_ != other.rows_)
        throw std::invalid_argument("Matrix dimensions must match for multiplication");
    Matrix result(rows_, other.cols_);
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < other.cols_; ++j) {
            result.at(i, j) = 0;
            for (int k = 0; k < cols_; ++k) {
                result.at(i, j) += at(i, k) * other.at(k, j);
            }
        }
    }
    return result;
}

void Matrix::operator+=(const Matrix& other)
{
    if (rows_ != other.rows_ || cols_ != other.cols_)
        throw std::invalid_argument("Matrix dimensions must match for addition");
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < cols_; ++j) {
            at(i, j) += other.at(i, j);
        }
    }
}

void Matrix::operator-=(const Matrix& other)
{
    if (rows_ != other.rows_ || cols_ != other.cols_)
        throw std::invalid_argument("Matrix dimensions must match for subtraction");
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < cols_; ++j) {
            at(i, j) -= other.at(i, j);
        }
    }
}

void Matrix::operator*=(const Matrix& other)
{
    if (cols_ != other.rows_)
        throw std::invalid_argument("Matrix dimensions must match for multiplication");
    Matrix result(rows_, other.cols_);
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < other.cols_; ++j) {
            result.at(i, j) = 0;
            for (int k = 0; k < cols_; ++k) {
                result.at(i, j) += at(i, k) * other.at(k, j);
            }
        }
    }
    *this = std::move(result);
}

void Matrix::hadamard(const Matrix& other)
{
    if (rows_ != other.rows_ || cols_ != other.cols_)
        throw std::invalid_argument("Matrix dimensions must match for Hadamard product");
        for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < cols_; ++j) {
            at(i, j) *= other.at(i, j);
        }
    }  
}

void Matrix::transpose()
{
    std::swap(rows_, cols_);
    std::swap(rowStride_, colStride_);
}