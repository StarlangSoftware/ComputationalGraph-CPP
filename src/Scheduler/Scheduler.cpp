//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "Scheduler.h"
#include <cmath>
#include <stdexcept>

using namespace std;

Scheduler::Scheduler(const double initialLearningRate) {
    this->initialLearningRate = initialLearningRate;
}

/**
 * Initializes a scheduler whose learning rate is not known yet. Its learning rate must be set with
 * setInitialLearningRate before it is called.
 */
Scheduler::Scheduler() {
    this->initialLearningRate = NAN;
}

double Scheduler::getInitialLearningRate() const {
    if (isnan(this->initialLearningRate)) {
        throw invalid_argument("Learning rate must be initialized first.");
    }
    return this->initialLearningRate;
}

void Scheduler::setInitialLearningRate(const double initialLearningRate) {
    this->initialLearningRate = initialLearningRate;
}
