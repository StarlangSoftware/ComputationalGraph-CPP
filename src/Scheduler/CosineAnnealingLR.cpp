//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "CosineAnnealingLR.h"
#include <cmath>

CosineAnnealingLR::CosineAnnealingLR(const double initialLearningRate, const double etaMin, const double tMax) : Scheduler(initialLearningRate) {
    this->etaMin = etaMin;
    this->tMax = tMax;
}

CosineAnnealingLR::CosineAnnealingLR(const double etaMin, const double tMax) : Scheduler() {
    this->etaMin = etaMin;
    this->tMax = tMax;
}

/**
 * Calculates the updated learning rate using the cosine annealing schedule.
 * The learning rate decreases over time according to a cosine function, and is bounded between the minimum
 * learning rate (etaMin) and the initial learning rate.
 * @param epoch current epoch of the optimizer.
 */
double CosineAnnealingLR::call(const int epoch) const {
    const double initialLearningRate = this->getInitialLearningRate();
    double progress = epoch / this->tMax;
    if (progress > 1.0) {
        progress = 1.0;
    }
    const double cosineValue = cos(M_PI * progress);
    return this->etaMin + 0.5 * (initialLearningRate - this->etaMin) * (1.0 + cosineValue);
}
