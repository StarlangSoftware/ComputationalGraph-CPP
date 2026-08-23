//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "DivideByDimensionSize.h"

DivideByDimensionSize::DivideByDimensionSize(const int dimension) {
    this->dimension = dimension;
}

/**
 * Performs a calculation where each element of the input tensor is divided by the size of the specified
 * dimension within the tensor's shape.
 * @param value The input tensor to be processed.
 * @return A new tensor where each element is divided by the size of the specified dimension.
 */
FunctionResults DivideByDimensionSize::calculate(const Tensor &value) {
    if (dimension == -1) {
        return FunctionResults(value);
    }
    const double* tensorValues = value.getData();
    const int size = value.getSize();
    const int dimensionSize = value.getShape()[dimension];
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        values[i] = (1.0 / dimensionSize) * tensorValues[i];
    }
    return FunctionResults(Tensor(values, value.getShape(), value.getShapeSize()));
}

/**
 * Computes the derivative of the function where each element of the tensor is divided by the size of the
 * specified dimension, propagating the gradients during backpropagation.
 * @param value The input tensor that represents the forward pass output.
 * @param backward The backward tensor containing the gradients from the subsequent layers.
 * @return A tensor containing the computed gradients for the current operation.
 */
Tensor DivideByDimensionSize::derivative(const Tensor &value, const Tensor &backward) {
    if (dimension == -1) {
        return backward;
    }
    const double* backwardValues = backward.getData();
    const int size = backward.getSize();
    const int dimensionSize = value.getShape()[dimension];
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        values[i] = (1.0 / dimensionSize) * backwardValues[i];
    }
    return Tensor(values, value.getShape(), value.getShapeSize());
}
