//
// Created by Olcay YILDIZ on 26.01.2026.
//

#include "DELU.h"
#include <cmath>

DELU::DELU(const double a, const double b, const double xc) {
    this->a = a;
    this->b = b;
    this->xc = xc;
}

DELU::DELU() : DELU(1.0, 2.0, 1.25643) {
}

/**
 * Computes the DELU activation for the given value tensor.
 * @param value The tensor whose values are to be computed.
 * @return DELU(x).
 */
FunctionResults DELU::calculate(const Tensor &value) {
    const double* oldValues = value.getData();
    const int size = value.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        if (oldValues[i] > this->xc) {
            values[i] = oldValues[i];
        } else {
            values[i] = (exp(this->a * oldValues[i]) - 1) / this->b;
        }
    }
    return FunctionResults(Tensor(values, value.getShape(), value.getShapeSize()));
}

/**
 * Computes the derivative of the DELU activation function.
 * @param value output of the DELU(x).
 * @param backward Backward tensor.
 * @return Gradient value of the corresponding node.
 */
Tensor DELU::derivative(const Tensor &value, const Tensor &backward) {
    const double* oldValues = value.getData();
    const double* backwardValues = backward.getData();
    const int size = value.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        if (oldValues[i] > this->xc) {
            values[i] = backwardValues[i];
        } else {
            values[i] = backwardValues[i] * ((oldValues[i] * this->b + 1) * (this->a / this->b));
        }
    }
    return Tensor(values, value.getShape(), value.getShapeSize());
}
