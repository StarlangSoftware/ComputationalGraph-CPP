//
// Created by Olcay YILDIZ on 28.01.2026.
//

#include "StochasticGradientDescent.h"

StochasticGradientDescent::StochasticGradientDescent(Scheduler* scheduler) : Optimizer(scheduler){
}

StochasticGradientDescent::StochasticGradientDescent(Scheduler *scheduler, GradientClipping *gradientClipping) : Optimizer(scheduler, gradientClipping) {
}

/**
 * Sets the gradients (backward values) of the node to the learning rate times the backward values.
 * @param node The node whose gradients are to be set.
 */
void StochasticGradientDescent::setGradients(ComputationalNode* node) {
    const Tensor& backward = node->getBackward();
    const double* backwardValues = backward.getData();
    const int size = backward.getSize();
    const int* shape = backward.getShape();
    const int shapeSize = backward.getShapeSize();
    const double learningRate = getLearningRate();
    auto* values = new double[size];
    for (int i = 0; i < size; i++) {
        values[i] = backwardValues[i] * learningRate;
    }
    node->setBackward(Tensor(values, shape, shapeSize));
}
