//
// Created by Olcay YILDIZ on 26.01.2026.
//

#include "Negation.h"

/**
 * Negates the values of the given tensor.
 * @param value The tensor whose values are to be negated.
 * @return The negated tensor.
 */
FunctionResults Negation::calculate(const Tensor &value) {
    const double* oldValues = value.getData();
    const int size = value.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        values[i] = -oldValues[i];
    }
    return FunctionResults(Tensor(values, value.getShape(), value.getShapeSize()));
}

/**
 * Calculates the derivative of the Negation function.
 * @param value output of the Negation function.
 * @param backward Backward tensor.
 * @return Gradient value of the corresponding node.
 */
Tensor Negation::derivative(const Tensor &value, const Tensor &backward) {
    const double* backwardValues = backward.getData();
    const int size = backward.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        values[i] = -backwardValues[i];
    }
    return Tensor(values, value.getShape(), value.getShapeSize());
}
