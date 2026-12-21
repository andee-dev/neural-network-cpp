#include "matrix.hpp"
#include <stdexcept>
#include <iostream>
#include <utility>

namespace {
std::size_t checkedCount(uint32_t rows, uint32_t cols)
{
    const uint64_t count = uint64_t(rows) * cols;
    if (count > UINT32_MAX ||
        count > SIZE_MAX / sizeof(double)) {
        throw std::length_error("Matrix is too large");
    }
    return static_cast<std::size_t>(count);
}
}

Matrix::Matrix(uint32_t rows, uint32_t cols)
    : rows_(rows), cols_(cols), rowStride_(cols), data_(new double[checkedCount(rows, cols)])
{ }

Matrix::Matrix(uint32_t rows, uint32_t cols, double value)
    : rows_(rows), cols_(cols), rowStride_(cols), data_(new double[checkedCount(rows, cols)])
{
    for (uint32_t i = 0; i < rows * cols; ++i)
        data_[i] = value;
}

Matrix::Matrix(uint32_t rows, uint32_t cols, std::function<double()> getValue)
    : rows_(rows), cols_(cols), rowStride_(cols), data_(new double[checkedCount(rows, cols)])
{
    for (uint32_t i = 0; i < rows * cols; ++i)
        data_[i] = getValue();
}

Matrix::Matrix(const Matrix& other)
    : rows_(other.rows_), cols_(other.cols_), rowStride_(other.rowStride_), colStride_(other.colStride_), data_(new double[checkedCount(other.rows_, other.cols_)])
{
    for (uint32_t i = 0; i < rows_ * cols_; ++i)
        data_[i] = other.data_[i];
}
Matrix::Matrix(Matrix&& other) noexcept
    : rows_(other.rows_), cols_(other.cols_), rowStride_(other.rowStride_), colStride_(other.colStride_), data_(std::move(other.data_))
{
    other.data_ = nullptr;
    other.rows_ = 0;
    other.cols_ = 0;
    other.rowStride_ = 0;
    other.colStride_ = 0;
}

Matrix& Matrix::operator=(const Matrix& other)
{
    if (this == &other)
        return *this;
    if(rows_ != other.rows_ || cols_ != other.cols_)
    {
        data_ = std::make_unique<double[]>(checkedCount(other.rows_, other.cols_));
        rows_ = other.rows_;
        cols_ = other.cols_;
    }

    rowStride_ = other.rowStride_;
    colStride_ = other.colStride_;
   
    for (uint32_t i = 0; i < rows_ * cols_; ++i)
        data_[i] = other.data_[i];
    return *this;
}

Matrix& Matrix::operator=(Matrix&& other) noexcept
{
    if (this == &other)
        return *this;
    data_.reset();
    rows_ = other.rows_;
    cols_ = other.cols_;
    rowStride_ = other.rowStride_;
    colStride_ = other.colStride_;
    data_ = std::move(other.data_);
    other.data_ = nullptr;
    other.rows_ = 0;
    other.cols_ = 0;
    other.rowStride_ = 0;
    other.colStride_ = 0;
    return *this;
}

Matrix::~Matrix()
{
}

uint32_t Matrix::getRows() const
{
    return rows_;
}

uint32_t Matrix::getCols() const
{
    return cols_;
}

void Matrix::fill(double value)
{
    for (uint32_t i = 0; i < rows_ * cols_; ++i)
        data_[i] = value;
}   

void Matrix::print() const
{
    for (uint32_t i = 0; i < rows_; ++i) {
        for (uint32_t j = 0; j < cols_; ++j) {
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
    for (uint32_t i = 0; i < rows_; ++i) {
        for (uint32_t j = 0; j < cols_; ++j) {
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
    for (uint32_t i = 0; i < rows_; ++i) {
        for (uint32_t j = 0; j < cols_; ++j) {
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
    for (uint32_t i = 0; i < rows_; ++i) {
        for (uint32_t j = 0; j < other.cols_; ++j) {
            result.at(i, j) = 0;
            for (uint32_t k = 0; k < cols_; ++k) {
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
    for (uint32_t i = 0; i < rows_; ++i) {
        for (uint32_t j = 0; j < cols_; ++j) {
            at(i, j) += other.at(i, j);
        }
    }
}

void Matrix::operator-=(const Matrix& other)
{
    if (rows_ != other.rows_ || cols_ != other.cols_)
        throw std::invalid_argument("Matrix dimensions must match for subtraction");
    for (uint32_t i = 0; i < rows_; ++i) {
        for (uint32_t j = 0; j < cols_; ++j) {
            at(i, j) -= other.at(i, j);
        }
    }
}

void Matrix::operator*=(const Matrix& other)
{
    if (cols_ != other.rows_)
        throw std::invalid_argument("Matrix dimensions must match for multiplication");
    Matrix result(rows_, other.cols_);
    for (uint32_t i = 0; i < rows_; ++i) {
        for (uint32_t j = 0; j < other.cols_; ++j) {
            result.at(i, j) = 0;
            for (uint32_t k = 0; k < cols_; ++k) {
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
    for (uint32_t i = 0; i < rows_; ++i) {
        for (uint32_t j = 0; j < cols_; ++j) {
            at(i, j) *= other.at(i, j);
        }
    }  
}

void Matrix::transpose()
{
    std::swap(rows_, cols_);
    std::swap(rowStride_, colStride_);
}

Matrix Matrix::transposeMultiply(const Matrix& other) const
{
    if (getRows() != other.getRows())
        throw std::invalid_argument("Incompatible matrix dimensions");

    Matrix result(getCols(), other.getCols(), 0.0);

    for (uint32_t i = 0; i < getCols(); ++i)
        for (uint32_t j = 0; j < other.getCols(); ++j)
            for (uint32_t k = 0; k < getRows(); ++k)
                result.at(i, j) += at(k, i) * other.at(k, j);

    return result;
}
