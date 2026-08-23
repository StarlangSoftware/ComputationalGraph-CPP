//
// Created by Olcay YILDIZ on 27.01.2026.
//

#include "Optimizer.h"
#include <stdexcept>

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
 * Checks if broadcasting be applied to the corresponding node.
 * @param node The node to check.
 * @return The index of the dimension where broadcasting is to be applied. -1 if broadcasting is not to be applied.
 */
int Optimizer::broadcast(const ComputationalNode* node) {
    const Tensor& value = node->getValue();
    const Tensor& backward = node->getBackward();
    const int* v = value.getShape();
    const int* b = backward.getShape();
    const int shapeSize = value.getShapeSize();
    int index = -1;
    for (int i = 0; i < shapeSize; i++) {
        if (v[i] != b[i]) {
            if (v[i] == 1) {
                if (index != -1) {
                    return -1;
                }
                index = i;
            } else {
                throw invalid_argument("Value and Backward shapes are not compatible");
            }
        }
    }
    return index;
}

/**
 * Recursive helper function to update the values of learnable nodes.
 * @param visited A set of visited nodes.
 * @param node The current node being processed.
 */
void Optimizer::updateRecursive(set<ComputationalNode*>& visited, ComputationalNode* node) {
    visited.emplace(node);
    if (node->isLearnable()) {
        const int index = broadcast(node);
        if (index != -1) {
            const Tensor& value = node->getValue();
            const Tensor& backward = node->getBackward();
            int v = 1, b = 1;
            for (int i = value.getShapeSize() - 1; i >= index; i--) {
                v *= value.getShape()[i];
                b *= backward.getShape()[i];
            }
            const double* backwardValues = backward.getData();
            const int backwardSize = backward.getSize();
            auto* values = new double[value.getSize()]();
            for (int i = 0; i < backwardSize; i++) {
                for (int j = i; j < i + b; j++) {
                    values[((j - i) % v) + v * (j / b)] += backwardValues[j];
                }
                i += b - 1;
            }
            node->setBackward(Tensor(values, value.getShape(), value.getShapeSize()));
        }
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
