#include "Softmax.h"
#include <algorithm>
#include <cmath>
#include <limits>

using namespace std;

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
    for (int start = 0; start < size; start += lastDimensionSize) {
        const int end = start + lastDimensionSize;
        double maxValue = -numeric_limits<double>::infinity();
        for (int i = start; i < end; i++) {
            maxValue = max(maxValue, oldValues[i]);
        }
        double sum = 0.0;
        for (int i = start; i < end; i++) {
            values[i] = exp(oldValues[i] - maxValue);
            sum += values[i];
        }
        for (int i = start; i < end; i++) {
            values[i] /= sum;
        }
    }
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
