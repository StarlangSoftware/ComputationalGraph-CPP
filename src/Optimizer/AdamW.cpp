//
// Created by Olcay YILDIZ on 28.01.2026.
//

#include "AdamW.h"

AdamW::AdamW(Scheduler* scheduler, const double beta1, const double beta2, const double epsilon,
    const double weightDecay) : Adam(scheduler, beta1, beta2, epsilon) {
    this->weightDecay = weightDecay;
}

AdamW::AdamW(Scheduler *scheduler, const double beta1, const double beta2, const double epsilon,
             const double weightDecay, GradientClipping *gradientClipping) : Adam(scheduler, beta1, beta2, epsilon, gradientClipping) {
    this->weightDecay = weightDecay;
}

/**
 * Sets the gradients for the given node using the AdamW optimization algorithm.
 * @param node The node whose gradients are to be set.
 */
void AdamW::setGradients(ComputationalNode* node) {
    const Tensor& backward = node->getBackward();
    const int* shape = backward.getShape();
    const int shapeSize = backward.getShapeSize();
    const int size = backward.getSize();
    double* gradients = calculate(node);
    const double* values = node->getValue().getData();
    const double learningRate = getLearningRate();
    for (int i = 0; i < size; i++) {
        gradients[i] += learningRate * weightDecay * values[i];
    }
    node->setBackward(Tensor(gradients, shape, shapeSize));
}
