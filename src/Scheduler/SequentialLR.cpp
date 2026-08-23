//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "SequentialLR.h"
#include <stdexcept>
#include <string>

/**
 * Chains the given schedulers. Each scheduler is called until the corresponding milestone is reached.
 * @param initialLearningRate Initial learning rate of the first scheduler.
 * @param schedulers Schedulers to be chained.
 * @param milestones Epochs at which the scheduler is switched to the next one.
 */
SequentialLR::SequentialLR(const double initialLearningRate, const vector<Scheduler *> &schedulers,
                           const vector<int> &milestones) : Scheduler(initialLearningRate) {
    validate(schedulers, milestones);
    this->schedulers = schedulers;
    this->milestones = milestones;
    schedulers[0]->setInitialLearningRate(initialLearningRate);
    for (int i = 1; i < schedulers.size(); i++) {
        int previousLength;
        if (i == 1) {
            previousLength = milestones[0];
        } else {
            previousLength = milestones[i - 1] - milestones[i - 2];
        }
        schedulers[i]->setInitialLearningRate(schedulers[i - 1]->call(previousLength));
    }
}

/**
 * Checks whether the given schedulers and milestones can be chained. Deallocates the given schedulers before
 * throwing, since this scheduler takes their ownership.
 *
 * @param schedulers Schedulers to be chained.
 * @param milestones Epochs at which the scheduler is switched to the next one.
 */
void SequentialLR::validate(const vector<Scheduler *> &schedulers, const vector<int> &milestones) {
    string message;
    if (schedulers.size() != milestones.size() + 1) {
        message = "Schedulers and milestones must be matching in size.";
    } else if (schedulers.size() != 1 && milestones[0] < 1) {
        message = "First milestone must be bigger than 0.";
    } else {
        for (int i = 0; i + 1 < milestones.size(); i++) {
            if (milestones[i + 1] < 0) {
                message = "Milestones must be positive.";
                break;
            }
            if (milestones[i + 1] <= milestones[i]) {
                message = "Milestones must be increasing.";
                break;
            }
        }
    }
    if (!message.empty()) {
        for (const auto scheduler : schedulers) {
            delete scheduler;
        }
        throw invalid_argument(message);
    }
}

SequentialLR::~SequentialLR() {
    for (const auto scheduler : this->schedulers) {
        delete scheduler;
    }
}

vector<int> SequentialLR::helper(const int epoch, const int min, const int max) const {
    const int mid = (min + max) / 2;
    if (milestones[mid] == epoch) {
        return {mid + 1, 0};
    }
    if (milestones[mid] > epoch) {
        if (mid - 1 >= 0) {
            if (milestones[mid - 1] < epoch) {
                return {mid, epoch - milestones[mid - 1]};
            }
            return helper(epoch, min, mid);
        }
        return {0, epoch};
    }
    if (mid + 1 < milestones.size()) {
        if (milestones[mid + 1] > epoch) {
            return {mid + 1, epoch - milestones[mid]};
        }
        return helper(epoch, mid, max);
    }
    return {mid + 1, epoch - milestones[mid]};
}

vector<int> SequentialLR::getIndexes(const int epoch) const {
    return helper(epoch, 0, static_cast<int>(milestones.size()));
}

/**
 * Calls the scheduler corresponding to the given epoch.
 * @param epoch current epoch of the optimizer.
 */
double SequentialLR::call(const int epoch) const {
    vector<int> indexes;
    if (schedulers.size() != 1) {
        indexes = getIndexes(epoch);
    } else {
        indexes = {0, epoch};
    }
    return schedulers[indexes[0]]->call(indexes[1]);
}
