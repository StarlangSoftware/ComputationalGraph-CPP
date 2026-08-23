//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "MultiplyByConstant.h"

MultiplyByConstant::MultiplyByConstant(const double constant) {
    this->constant = constant;
}

/**
 * Computes a new tensor by scaling all elements of the input tensor by a predetermined constant value.
 * @param tensor The input tensor whose values are to be scaled.
 * @return A new tensor where each element is the result of multiplying the corresponding element in the input
 * tensor by the constant value.
 */
FunctionResults MultiplyByConstant::calculate(const Tensor &tensor) {
    const double* tensorValues = tensor.getData();
    const int size = tensor.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        values[i] = constant * tensorValues[i];
    }
    return FunctionResults(Tensor(values, tensor.getShape(), tensor.getShapeSize()));
}

/**
 * Computes the derivative of the MultiplyByConstant operation.
 * @param value The input tensor from the forward pass.
 * @param backward The backward tensor representing the gradient of the loss with respect to the output tensor.
 * @return A tensor containing the gradient of the loss with respect to the input tensor.
 */
Tensor MultiplyByConstant::derivative(const Tensor &value, const Tensor &backward) {
    const double* backwardValues = backward.getData();
    const int size = backward.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        values[i] = constant * backwardValues[i];
    }
    return Tensor(values, value.getShape(), value.getShapeSize());
}
