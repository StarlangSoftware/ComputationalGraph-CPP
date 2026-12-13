//
// Created by Olcay YILDIZ on 27.01.2026.
//

#include "Optimizer.h"

Optimizer::Optimizer(Scheduler *scheduler, GradientClipping *gradientClipping) {
    this->scheduler = scheduler;
    this->gradientClipping = gradientClipping;
    this->epoch = 0;
}

Optimizer::Optimizer(Scheduler *scheduler) : Optimizer(scheduler, nullptr) {
}

Optimizer::~Optimizer() {
    delete this->scheduler;
    delete this->gradientClipping;
}

/**
 * Updates the epoch of the optimizer.
 */
void Optimizer::incrementEpoch() {
    this->epoch++;
}

/**
 * Recursive helper function to update the values of learnable nodes.
 * @param visited A set of visited nodes.
 * @param node The current node being processed.
 */
void Optimizer::updateRecursive(set<ComputationalNode*>& visited, ComputationalNode* node) {
    visited.emplace(node);
    if (node->isLearnable()) {
        if (this->gradientClipping != nullptr) {
            node->setBackward(this->gradientClipping->clip(node->getBackward()));
        }
        this->setGradients(node);
        node->updateValue();
    }
    for (int t = 0; t < node->childrenSize(); t++) {
        ComputationalNode* child = node->getChild(t);
        if (!visited.contains(child)) {
            updateRecursive(visited, child);
        }
    }
}

/**
 * Updates the values of all learnable nodes in the graph.
 * @param leafNodes input nodes of the graph.
 */
void Optimizer::updateValues(const vector<ComputationalNode*>& leafNodes) {
    set<ComputationalNode*> visited;
    for (ComputationalNode* node : leafNodes) {
        if (!visited.contains(node)) {
            updateRecursive(visited, node);
        }
    }
}

double Optimizer::getLearningRate() const {
    return this->scheduler->call(this->epoch);
}
