#include "Tanh.h"
#include <cmath>

/**
 * Computes the Tanh activation for the given tensor.
 * @param tensor The tensor whose values are to be computed.
 * @return Tanh(x).
 */
FunctionResults Tanh::calculate(const Tensor &tensor) {
    const double* oldValues = tensor.getData();
    const int size = tensor.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        values[i] = tanh(oldValues[i]);
    }
    return FunctionResults(Tensor(values, tensor.getShape(), tensor.getShapeSize()));
}

/**
 * Computes the derivative of the Tanh activation function.
 * @param value output of the Tanh(x).
 * @param backward Backward tensor.
 * @return Gradient value of the corresponding node.
 */
Tensor Tanh::derivative(const Tensor &value, const Tensor &backward) {
    const double* oldValues = value.getData();
    const double* backwardValues = backward.getData();
    const int size = value.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        const double oldValue = oldValues[i];
        values[i] = (1 - oldValue * oldValue) * backwardValues[i];
    }
    return Tensor(values, value.getShape(), value.getShapeSize());
}
