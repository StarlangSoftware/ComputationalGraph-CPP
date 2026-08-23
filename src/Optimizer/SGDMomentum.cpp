//
// Created by Olcay YILDIZ on 28.01.2026.
//

#include "SGDMomentum.h"

SGDMomentum::SGDMomentum(Scheduler* scheduler, const double momentum) : Optimizer(scheduler){
    this->momentum = momentum;
}

SGDMomentum::SGDMomentum(Scheduler *scheduler, const double momentum, GradientClipping *gradientClipping) : Optimizer(scheduler, gradientClipping) {
    this->momentum = momentum;
}

SGDMomentum::~SGDMomentum() {
    for (const auto& [node, velocity] : velocityMap) {
        delete[] velocity;
    }
}

/**
 * Calculates the new gradients by combining the current gradient with the previous velocity.
 * It updates the internal velocity state and modifies the node's backward tensor
 * to reflect the momentum-adjusted update step.
 *
 * @param node The node whose gradients are to be set.
 */
void SGDMomentum::setGradients(ComputationalNode* node) {
    const Tensor& backward = node->getBackward();
    const double* backwardValues = backward.getData();
    const int backwardSize = backward.getSize();
    const int* shape = backward.getShape();
    const int shapeSize = backward.getShapeSize();
    auto* velocity = new double[backwardSize];
    for (int i = 0; i < backwardSize; i++) {
        velocity[i] = (1 - momentum) * backwardValues[i];
    }
    if (velocityMap.contains(node)) {
        const double* previousVelocity = velocityMap[node];
        for (int i = 0; i < backwardSize; i++) {
            velocity[i] += previousVelocity[i] * momentum;
        }
        delete[] previousVelocity;
    }
    velocityMap[node] = velocity;
    const double learningRate = getLearningRate();
    auto* newValues = new double[backwardSize];
    for (int i = 0; i < backwardSize; i++) {
        newValues[i] = velocity[i] * learningRate;
    }
    node->setBackward(Tensor(newValues, shape, shapeSize));
}
