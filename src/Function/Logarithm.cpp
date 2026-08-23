//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "Logarithm.h"
#include <cmath>
#include <stdexcept>

/**
 * Applies the natural logarithm function to each element of the input tensor.
 * @param value The tensor whose elements are to be transformed using the natural logarithm.
 * @return log(x) and x.
 */
FunctionResults Logarithm::calculate(const Tensor &value) {
    const double* oldValues = value.getData();
    const int size = value.getSize();
    auto* values = new double[size];
    auto* context = new double[size];
    for (int i = 0; i < size; i++) {
        if (oldValues[i] <= 0) {
            delete[] values;
            delete[] context;
            throw invalid_argument("Logarithm function input must be strictly positive. Found: " + std::to_string(oldValues[i]));
        }
        values[i] = log(oldValues[i]);
        context[i] = oldValues[i];
    }
    return {Tensor(values, value.getShape(), value.getShapeSize()), Tensor(context, value.getShape(), value.getShapeSize())};
}

/**
 * Computes the derivative of the Logarithm function.
 * @param value input of the Logarithm(x).
 * @param backward Backward tensor.
 * @return Gradient value of the corresponding node.
 */
Tensor Logarithm::derivative(const Tensor &value, const Tensor &backward) {
    const double* tensorValues = value.getData();
    const double* backwardValues = backward.getData();
    const int size = value.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        values[i] = (1.0 / tensorValues[i]) * backwardValues[i];
    }
    return Tensor(values, value.getShape(), value.getShapeSize());
}
