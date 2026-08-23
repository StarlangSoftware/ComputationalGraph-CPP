//
// Created by Olcay YILDIZ on 28.01.2026.
//

#include "NeuralNetworkParameter.h"
#include "Initialization/RandomInitialization.h"
#include "Loss/CrossEntropyLoss.h"

NeuralNetworkParameter::NeuralNetworkParameter(const int seed, const int epoch, Optimizer *optimizer,
    Initialization* initialization, Loss* lossFunction, const double dropout, const int batchDimension) {
    this->seed = seed;
    this->epoch = epoch;
    this->optimizer = optimizer;
    this->initialization = initialization;
    this->lossFunction = lossFunction;
    this->dropout = dropout;
    this->batchDimension = batchDimension;
}

NeuralNetworkParameter::NeuralNetworkParameter(const int seed, const int epoch, Optimizer *optimizer)
    : NeuralNetworkParameter(seed, epoch, optimizer, new RandomInitialization(), new CrossEntropyLoss(), 0.0, -1) {
}

NeuralNetworkParameter::NeuralNetworkParameter(const int seed, const int epoch, Optimizer *optimizer,
    Loss *lossFunction, const double dropout)
    : NeuralNetworkParameter(seed, epoch, optimizer, new RandomInitialization(), lossFunction, dropout, -1) {
}

NeuralNetworkParameter::~NeuralNetworkParameter() {
    delete optimizer;
    delete initialization;
    delete lossFunction;
}

Optimizer * NeuralNetworkParameter::getOptimizer() const {
    return optimizer;
}

int NeuralNetworkParameter::getEpoch() const {
    return epoch;
}

/**
 * Initializes the weights of the given shape with the initialization strategy of the parameters.
 * @param shape Shape of the weight tensor.
 * @param randomEngine Random engine used while generating the values.
 * @return Initialized weight tensor.
 */
Tensor NeuralNetworkParameter::initializeWeights(const int* shape, const int shapeSize, default_random_engine &randomEngine) const {
    return initialization->initialize(shape, shapeSize, randomEngine);
}

Tensor NeuralNetworkParameter::initializeWeights(const initializer_list<int> shape, default_random_engine &randomEngine) const {
    return initialization->initialize(shape.begin(), static_cast<int>(shape.size()), randomEngine);
}

double NeuralNetworkParameter::getDropout() const {
    return dropout;
}

Loss * NeuralNetworkParameter::getLossFunction() const {
    return lossFunction;
}

int NeuralNetworkParameter::getBatchDimension() const {
    return batchDimension;
}

int NeuralNetworkParameter::getSeed() const {
    return seed;
}
