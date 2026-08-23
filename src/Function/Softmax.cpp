#include "Softmax.h"
#include <cmath>

/**
 * Computes the Softmax activation for the given tensor.
 * @param tensor The tensor whose values are to be computed.
 * @return Softmax(x).
 */
FunctionResults Softmax::calculate(const Tensor &tensor) {
    const double* oldValues = tensor.getData();
    const int size = tensor.getSize();
    const int lastDimensionSize = tensor.getShape()[tensor.getShapeSize() - 1];
    auto* values = new double[size];
    auto* sumList = new double[size / lastDimensionSize];
    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        sum += exp(oldValues[i]);
        if ((i + 1) % lastDimensionSize == 0) {
            sumList[i / lastDimensionSize] = sum;
            sum = 0.0;
        }
    }
    for (int i = 0; i < size; i++) {
        values[i] = exp(oldValues[i]) / sumList[i / lastDimensionSize];
    }
    delete[] sumList;
    return FunctionResults(Tensor(values, tensor.getShape(), tensor.getShapeSize()));
}

/**
 * Computes the derivative of the Softmax activation function.
 * @param tensor output of the Softmax(x).
 * @param backward Backward tensor.
 * @return Gradient value of the corresponding node.
 */
Tensor Softmax::derivative(const Tensor &tensor, const Tensor &backward) {
    const double* oldValuesTensor = tensor.getData();
    const double* oldValuesBackward = backward.getData();
    const int size = tensor.getSize();
    const int lastDimensionSize = tensor.getShape()[tensor.getShapeSize() - 1];
    auto* values = new double[size];
    double total = 0.0;
    for (int i = 0; i < size; i++) {
        total += oldValuesTensor[i] * oldValuesBackward[i];
        if ((i + 1) % lastDimensionSize == 0) {
            const int startIndex = (i / lastDimensionSize) * lastDimensionSize;
            for (int j = 0; j < lastDimensionSize; j++) {
                values[startIndex + j] = oldValuesBackward[startIndex + j] - total;
            }
            total = 0.0;
        }
    }
    return tensor.hadamardProduct(Tensor(values, tensor.getShape(), tensor.getShapeSize()));
}
