#include "Sigmoid.h"
#include <cmath>

/**
 * Computes the Sigmoid activation for the given tensor.
 * @param value The tensor whose values are to be computed.
 * @return Sigmoid(x).
 */
FunctionResults Sigmoid::calculate(const Tensor &value) {
    const double* tensorValues = value.getData();
    const int size = value.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        values[i] = 1.0 / (1.0 + exp(-tensorValues[i]));
    }
    return FunctionResults(Tensor(values, value.getShape(), value.getShapeSize()));
}

/**
 * Computes the derivative of the Sigmoid activation function.
 * @param tensor output of the Sigmoid(x).
 * @param backward Backward tensor.
 * @return Gradient value of the corresponding node.
 */
Tensor Sigmoid::derivative(const Tensor &tensor, const Tensor &backward) {
    const double* tensorValues = tensor.getData();
    const double* backwardValues = backward.getData();
    const int size = tensor.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        const double val = tensorValues[i];
        values[i] = val * (1 - val) * backwardValues[i];
    }
    return Tensor(values, tensor.getShape(), tensor.getShapeSize());
}
