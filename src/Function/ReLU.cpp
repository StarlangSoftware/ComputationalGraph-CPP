#include "ReLU.h"

/**
 * Computes the ReLU activation for the given tensor.
 * @param value The tensor whose values are to be computed.
 * @return ReLU(x).
 */
FunctionResults ReLU::calculate(const Tensor &value) {
    const double* oldValues = value.getData();
    const int size = value.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        values[i] = oldValues[i] > 0 ? oldValues[i] : 0.0;
    }
    return FunctionResults(Tensor(values, value.getShape(), value.getShapeSize()));
}

/**
 * Computes the derivative of the ReLU activation function.
 * @param value output of the ReLU(x).
 * @param backward Backward tensor.
 * @return Gradient value of the corresponding node.
 */
Tensor ReLU::derivative(const Tensor &value, const Tensor &backward) {
    const double* oldValues = value.getData();
    const double* backwardValues = backward.getData();
    const int size = value.getSize();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        values[i] = oldValues[i] > 0 ? backwardValues[i] : 0.0;
    }
    return Tensor(values, value.getShape(), value.getShapeSize());
}
