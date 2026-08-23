//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "StepLR.h"
#include <cmath>

StepLR::StepLR(const double initialLearningRate, const double etaDecrease, const int stepSize) : ExponentialLR(initialLearningRate, etaDecrease) {
    this->stepSize = stepSize;
}

StepLR::StepLR(const double etaDecrease, const int stepSize) : ExponentialLR(etaDecrease) {
    this->stepSize = stepSize;
}

/**
 * Computes the updated learning rate based on a step decay schedule.
 * The learning rate is reduced at regular intervals determined by the step size. The decay factor is applied
 * to every stepSize epoch to calculate the new learning rate.
 * @param epoch current epoch of the optimizer.
 */
double StepLR::call(const int epoch) const {
    const int period = epoch / this->stepSize;
    return this->getInitialLearningRate() * pow(this->etaDecrease, period);
}
