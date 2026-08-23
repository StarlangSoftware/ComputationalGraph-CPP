//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "AdditionByConstant.h"

AdditionByConstant::AdditionByConstant(const double constant) {
    this->constant = constant;
}

/**
 * Computes a new tensor where a constant value is added to each element of the input tensor.
 * @param tensor The input tensor containing the data and shape.
 * @return A new tensor with the constant value added to each element, retaining the same shape as the input tensor.
 */
FunctionResults AdditionByConstant::calculate(const Tensor &tensor) {
    const double* tensorValues = tensor.getData();
    const int size = tensor.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        values[i] = constant + tensorValues[i];
    }
    return FunctionResults(Tensor(values, tensor.getShape(), tensor.getShapeSize()));
}

/**
 * Computes the derivative of the function given the output tensor and a backward tensor.
 * @param value The output tensor of the function.
 * @param backward The backward tensor representing the gradient from the subsequent layer.
 * @return backward
 */
Tensor AdditionByConstant::derivative(const Tensor &value, const Tensor &backward) {
    return backward;
}
