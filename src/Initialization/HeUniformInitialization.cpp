//
// Created by Olcay YILDIZ on 27.01.2026.
//

#include "HeUniformInitialization.h"
#include <cmath>

/**
 * Initializes a weight tensor using the He Uniform Initialization strategy.
 * This strategy is designed to maintain a suitable variance of weights in neural networks with ReLU
 * activation functions by scaling the weights according to the input and output dimensions of the layer
 * being initialized.
 *
 * @param shape Shape of the tensor to be initialized. The second-to-last element specifies the number of
 *              rows, and the last element specifies the number of columns.
 * @param shapeSize Number of dimensions of the tensor.
 * @param randomEngine The default_random_engine instance used for generating values.
 * @return A Tensor representing the initialized weight tensor with the specified shape.
 */
Tensor HeUniformInitialization::initialize(const int* shape, const int shapeSize, default_random_engine& randomEngine) {
    const int row = shape[shapeSize - 2];
    const int column = shape[shapeSize - 1];
    int total = 1;
    for (int i = 0; i < shapeSize; i++) {
        total *= shape[i];
    }
    auto* data = new double[total];
    uniform_real_distribution <> distribution (0, 1);
    for (int i = 0; i < total; i++) {
        data[i] = ((sqrt(6.0 / column) + sqrt(6.0 / row)) * distribution(randomEngine)) - sqrt(6.0 / row);
    }
    return Tensor(data, shape, shapeSize);
}
