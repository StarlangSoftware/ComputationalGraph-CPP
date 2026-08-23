//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "ExponentialLR.h"
#include <cmath>

ExponentialLR::ExponentialLR(const double initialLearningRate, const double etaDecrease) : Scheduler(initialLearningRate) {
    this->etaDecrease = etaDecrease;
}

ExponentialLR::ExponentialLR(const double etaDecrease) : Scheduler() {
    this->etaDecrease = etaDecrease;
}

/**
 * Computes the updated learning rate based on an exponential decay schedule.
 * The learning rate decreases exponentially over epochs, where the rate of decay is determined by the
 * etaDecrease factor.
 * @param epoch current epoch of the optimizer.
 */
double ExponentialLR::call(const int epoch) const {
    return this->getInitialLearningRate() * pow(this->etaDecrease, epoch);
}
