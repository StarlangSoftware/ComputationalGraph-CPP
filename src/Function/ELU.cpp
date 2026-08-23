//
// Created by Olcay YILDIZ on 26.01.2026.
//

#include "ELU.h"
#include <cmath>

ELU::ELU(const double a) {
    this->a = a;
}

ELU::ELU() : ELU(1.0) {
}

/**
 * Computes the ELU activation for the given tensor.
 * @param value The tensor whose values are to be computed.
 * @return ELU(x).
 */
FunctionResults ELU::calculate(const Tensor &value) {
    const double* oldValues = value.getData();
    const int size = value.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        if (oldValues[i] < 0) {
            values[i] = a * (exp(oldValues[i]) - 1);
        } else {
            values[i] = oldValues[i];
        }
    }
    return FunctionResults(Tensor(values, value.getShape(), value.getShapeSize()));
}

/**
 * Computes the derivative of the ELU activation function.
 * @param value output of the ELU(x).
 * @param backward Backward tensor.
 * @return Gradient value of the corresponding node.
 */
Tensor ELU::derivative(const Tensor &value, const Tensor &backward) {
    const double* oldValues = value.getData();
    const double* backwardValues = backward.getData();
    const int size = value.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        if (oldValues[i] < 0) {
            values[i] = (oldValues[i] + a) * backwardValues[i];
        } else {
            values[i] = backwardValues[i];
        }
    }
    return Tensor(values, value.getShape(), value.getShapeSize());
}
