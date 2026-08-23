//
// Created by Olcay YILDIZ on 28.01.2026.
//

#ifndef COMPUTATIONALGRAPH_NEURALNETWORKPARAMETER_H
#define COMPUTATIONALGRAPH_NEURALNETWORKPARAMETER_H
#include <initializer_list>
#include <random>
#include <Tensor.h>

#include "Initialization/Initialization.h"
#include "Loss/Loss.h"
#include "Optimizer/Optimizer.h"

using namespace std;

class NeuralNetworkParameter {
private:
    Optimizer* optimizer;
    int epoch;
    int seed;
    Initialization* initialization;
    Loss* lossFunction;
    double dropout;
    int batchDimension;
public:
    NeuralNetworkParameter(int seed, int epoch, Optimizer* optimizer, Initialization* initialization, Loss* lossFunction, double dropout, int batchDimension);
    NeuralNetworkParameter(int seed, int epoch, Optimizer* optimizer);
    NeuralNetworkParameter(int seed, int epoch, Optimizer* optimizer, Loss* lossFunction, double dropout);
    ~NeuralNetworkParameter();
    [[nodiscard]] Optimizer* getOptimizer() const;
    [[nodiscard]] int getEpoch() const;
    [[nodiscard]] Tensor initializeWeights(const int* shape, int shapeSize, default_random_engine& randomEngine) const;
    [[nodiscard]] Tensor initializeWeights(initializer_list<int> shape, default_random_engine& randomEngine) const;
    [[nodiscard]] double getDropout() const;
    [[nodiscard]] Loss* getLossFunction() const;
    [[nodiscard]] int getBatchDimension() const;
    [[nodiscard]] int getSeed() const;
};


#endif //COMPUTATIONALGRAPH_NEURALNETWORKPARAMETER_H
