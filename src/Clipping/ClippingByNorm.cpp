//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "ClippingByNorm.h"
#include <cmath>

ClippingByNorm::ClippingByNorm(const double factor) : GradientClipping(factor) {
}

/**
 * Clips the gradient values of the given tensor based on the norm of its elements.
 * If the norm of the gradient values exceeds a predefined threshold (factor), the values are scaled to limit
 * the norm to the threshold. Otherwise, the original gradient values are returned.
 * @param backward The tensor representing the gradients to be clipped.
 * @return A tensor with clipped gradient values if the norm exceeded the threshold, or the original tensor if not.
 */
Tensor ClippingByNorm::clip(const Tensor &backward) const {
    const double* backwardValues = backward.getData();
    const int size = backward.getSize();
    double norm = 0.0;
    for (int i = 0; i < size; i++) {
        norm += backwardValues[i] * backwardValues[i];
    }
    norm = sqrt(norm);
    const double factor = getFactor();
    if (norm > factor) {
        auto* gradient = new double[size];
        for (int i = 0; i < size; i++) {
            gradient[i] = (backwardValues[i] / norm) * factor;
        }
        return Tensor(gradient, backward.getShape(), backward.getShapeSize());
    }
    return backward;
}
