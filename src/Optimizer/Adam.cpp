//
// Created by Olcay YILDIZ on 28.01.2026.
//

#include "Adam.h"
#include <cmath>

Adam::Adam(Scheduler* scheduler, const double beta1, const double beta2, const double epsilon) : SGDMomentum(scheduler, beta1){
    this->beta2 = beta2;
    this->epsilon = epsilon;
    this->currentBeta1 = 1;
    this->currentBeta2 = 1;
}

Adam::Adam(Scheduler *scheduler, const double beta1, const double beta2, const double epsilon,
           GradientClipping *gradientClipping) : SGDMomentum(scheduler, beta1, gradientClipping) {
    this->beta2 = beta2;
    this->epsilon = epsilon;
    this->currentBeta1 = 1;
    this->currentBeta2 = 1;
}

Adam::~Adam() {
    for (const auto& [node, momentumValues] : momentumMap) {
        delete[] momentumValues;
    }
}

/**
 * Calculates the gradient updates using the Adam optimization algorithm.
 * This implementation follows a multi-pass approach:
 * <ol>
 * <li><b>First Pass:</b> Calculates the weighted current gradients for both the first moment (momentum)
 * and the second moment (velocity/squared gradients).</li>
 * <li><b>Second Pass (Conditional):</b> If historical data exists, adds the decayed previous
 * momentum and velocity values to the current ones.</li>
 * <li><b>State Update:</b> Stores the raw calculated moments into the history maps.</li>
 * <li><b>Bias Correction:</b> Normalizes the moments by dividing them by <code>(1 - (beta)^t)</code>
 * to account for initialization bias.</li>
 * <li><b>Final Pass:</b> Computes the parameter update using the adaptive learning rate formula:
 * <code>(new_momentum / (sqrt(new_velocity) + epsilon)) * learningRate</code>.</li>
 * </ol>
 *
 * @param node The node whose gradients are to be set.
 */
double* Adam::calculate(const ComputationalNode* node) {
    const Tensor& backward = node->getBackward();
    const double* backwardValues = backward.getData();
    const int backwardSize = backward.getSize();
    auto* newMomentum = new double[backwardSize];
    auto* newVelocity = new double[backwardSize];
    for (int i = 0; i < backwardSize; i++) {
        const double backwardValue = backwardValues[i];
        newMomentum[i] = (1 - momentum) * backwardValue;
        newVelocity[i] = (1 - beta2) * (backwardValue * backwardValue);
    }
    auto* key = const_cast<ComputationalNode*>(node);
    if (momentumMap.contains(key)) {
        const double* previousMomentum = momentumMap[key];
        const double* previousVelocity = velocityMap[key];
        for (int i = 0; i < backwardSize; i++) {
            newVelocity[i] += beta2 * previousVelocity[i];
            newMomentum[i] += momentum * previousMomentum[i];
        }
        delete[] previousMomentum;
        delete[] previousVelocity;
    }
    momentumMap[key] = newMomentum;
    velocityMap[key] = newVelocity;
    auto* newValues = new double[backwardSize];
    const double learningRate = getLearningRate();
    for (int i = 0; i < backwardSize; i++) {
        const double correctedMomentum = newMomentum[i] / (1 - currentBeta1);
        const double correctedVelocity = newVelocity[i] / (1 - currentBeta2);
        newValues[i] = (correctedMomentum / (sqrt(correctedVelocity) + epsilon)) * learningRate;
    }
    return newValues;
}

/**
 * Sets the gradients for the given node using the Adam optimization algorithm.
 * @param node The node whose gradients are to be set.
 */
void Adam::setGradients(ComputationalNode* node) {
    const Tensor& backward = node->getBackward();
    const int* shape = backward.getShape();
    const int shapeSize = backward.getShapeSize();
    node->setBackward(Tensor(calculate(node), shape, shapeSize));
}

/**
 * Updates the values of all learnable nodes and momentum values of the graph.
 * @param leafNodes input nodes of the graph.
 */
void Adam::updateValues(const vector<ComputationalNode*>& leafNodes) {
    currentBeta1 *= momentum;
    currentBeta2 *= beta2;
    Optimizer::updateValues(leafNodes);
}
