//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "Softplus.h"
#include <cmath>

/**
 * Computes the Softplus activation function for the given tensor.
 * The Softplus function is defined as ln(1 + exp(x)) and is applied element-wise.
 * @param value The input tensor whose values are to be computed.
 * @return A new tensor with the Softplus activation applied to each element.
 */
FunctionResults Softplus::calculate(const Tensor &value) {
    const double* tensorValues = value.getData();
    const int size = value.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        values[i] = log(1.0 + exp(tensorValues[i]));
    }
    return FunctionResults(Tensor(values, value.getShape(), value.getShapeSize()));
}

/**
 * Computes the derivative of the Softplus activation function.
 * @param value The output tensor of the Softplus activation.
 * @param backward The backward tensor used for gradient propagation.
 * @return A tensor representing the gradient values for the corresponding input.
 */
Tensor Softplus::derivative(const Tensor &value, const Tensor &backward) {
    const double* tensorValues = value.getData();
    const double* backwardValues = backward.getData();
    const int size = value.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        values[i] = (1 - exp(-tensorValues[i])) * backwardValues[i];
    }
    return Tensor(values, value.getShape(), value.getShapeSize());
}
