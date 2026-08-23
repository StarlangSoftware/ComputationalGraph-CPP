//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "ClippingByValue.h"
#include <algorithm>

ClippingByValue::ClippingByValue(const double factor) : GradientClipping(factor) {
}

/**
 * Clips the gradient values of the given tensor element-wise based on a predefined threshold (factor).
 * Each gradient value is constrained within the range [-factor, factor].
 * @param backward The tensor representing the gradients to be clipped.
 * @return A tensor with each gradient value clipped to the range [-factor, factor].
 */
Tensor ClippingByValue::clip(const Tensor &backward) const {
    const double* backwardValues = backward.getData();
    const int size = backward.getSize();
    const double factor = getFactor();
    auto* gradient = new double[size];
    for (int i = 0; i < size; i++) {
        gradient[i] = max(-factor, min(factor, backwardValues[i]));
    }
    return Tensor(gradient, backward.getShape(), backward.getShapeSize());
}
