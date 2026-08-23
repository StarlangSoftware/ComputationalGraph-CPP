//
// Created by Olcay YILDIZ on 27.01.2026.
//

#include "RandomInitialization.h"

/**
 * Initializes a tensor with random values sampled uniformly from the range [-0.01, 0.01].
 * This is a basic initialization strategy used to break symmetry between neurons.
 *
 * @param shape Shape of the tensor to be initialized.
 * @param shapeSize Number of dimensions of the tensor.
 * @param randomEngine The default_random_engine instance used for generating values.
 * @return A Tensor containing the randomly initialized values with the specified shape.
 */
Tensor RandomInitialization::initialize(const int* shape, const int shapeSize, default_random_engine& randomEngine) {
    int total = 1;
    for (int i = 0; i < shapeSize; i++) {
        total *= shape[i];
    }
    auto* data = new double[total];
    uniform_real_distribution <> distribution (0, 1);
    for (int i = 0; i < total; i++) {
        data[i] = -0.01 + 0.02 * distribution(randomEngine);
    }
    return Tensor(data, shape, shapeSize);
}
