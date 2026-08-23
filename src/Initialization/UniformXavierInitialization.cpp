//
// Created by Olcay YILDIZ on 27.01.2026.
//

#include "UniformXavierInitialization.h"
#include <cmath>

/**
 * Initializes a tensor using the Uniform Xavier Initialization strategy.
 * This method generates random values uniformly sampled from a range determined by the input and output
 * dimensions of the layer being initialized. It is particularly suited for neural networks with sigmoid or
 * hyperbolic tangent activation functions.
 *
 * @param shape Shape of the tensor to be initialized. The second-to-last element specifies the number of
 *              rows, and the last element specifies the number of columns.
 * @param shapeSize Number of dimensions of the tensor.
 * @param randomEngine The default_random_engine instance used for generating values.
 * @return A Tensor containing the randomly initialized values with the specified shape.
 */
Tensor UniformXavierInitialization::initialize(const int* shape, const int shapeSize, default_random_engine& randomEngine) {
    const int row = shape[shapeSize - 2];
    const int column = shape[shapeSize - 1];
    int total = 1;
    for (int i = 0; i < shapeSize; i++) {
        total *= shape[i];
    }
    auto* data = new double[total];
    uniform_real_distribution <> distribution (0, 1);
    for (int i = 0; i < total; i++) {
        data[i] = (2 * distribution(randomEngine) - 1) * sqrt(6.0 / (row + column));
    }
    return Tensor(data, shape, shapeSize);
}
