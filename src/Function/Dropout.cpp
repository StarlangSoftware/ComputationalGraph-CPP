//
// Created by Olcay YILDIZ on 26.01.2026.
//

#include "Dropout.h"

using namespace std;

Dropout::Dropout(const double p, const default_random_engine &randomEngine) {
    this->p = p;
    this->randomEngine = randomEngine;
}

/**
 * Computes the dropout values for the given value tensor.
 * @param value The tensor whose values are to be computed.
 * @return Dropout(x) and mask.
 */
FunctionResults Dropout::calculate(const Tensor &value) {
    const double multiplier = 1.0 / (1 - p);
    const double* oldValues = value.getData();
    const int size = value.getSize();
    auto* values = new double[size];
    auto* mask = new double[size];
    uniform_real_distribution <> distribution (0, 1);
    for (int i = 0; i < size; i++) {
        if (distribution(this->randomEngine) > p) {
            mask[i] = multiplier;
            values[i] = oldValues[i] * multiplier;
        } else {
            mask[i] = 0.0;
            values[i] = 0.0;
        }
    }
    return {Tensor(values, value.getShape(), value.getShapeSize()), Tensor(mask, value.getShape(), value.getShapeSize())};
}

/**
 * Calculates the derivative of the dropout.
 * @param value mask of the dropout.
 * @param backward Backward tensor.
 * @return Gradient value of the corresponding node.
 */
Tensor Dropout::derivative(const Tensor &value, const Tensor &backward) {
    return backward.hadamardProduct(value);
}
