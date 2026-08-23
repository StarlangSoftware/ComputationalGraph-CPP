//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "Power.h"
#include <cmath>

Power::Power(const int n) {
    this->n = n;
}

Power::Power() : Power(2) {
}

/**
 * Computes the Power of the given tensor.
 * @param value The tensor whose values are to be computed.
 * @return pow(x) and input tensor.
 */
FunctionResults Power::calculate(const Tensor &value) {
    const double* tensorValues = value.getData();
    const int size = value.getSize();
    auto* values = new double[size];
    auto* context = new double[size];
    for (int i = 0; i < size; i++) {
        values[i] = pow(tensorValues[i], n);
        context[i] = tensorValues[i];
    }
    return {Tensor(values, value.getShape(), value.getShapeSize()), Tensor(context, value.getShape(), value.getShapeSize())};
}

/**
 * Computes the derivative of the Power function.
 * @param value input of the Power(x).
 * @param backward Backward tensor.
 * @return Gradient value of the corresponding node.
 */
Tensor Power::derivative(const Tensor &value, const Tensor &backward) {
    const double* tensorValues = value.getData();
    const double* backwardValues = backward.getData();
    const int size = value.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        values[i] = n * pow(tensorValues[i], n - 1) * backwardValues[i];
    }
    return Tensor(values, value.getShape(), value.getShapeSize());
}
