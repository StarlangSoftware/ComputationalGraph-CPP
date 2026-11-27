//
// Created by Olcay Taner YILDIZ on 30.01.2026.
//

#include "NeuralNet.h"
#include "../src/Function/Dropout.h"
#include "../src/Function/ELU.h"
#include "../src/Function/Sigmoid.h"
#include "../src/Function/Softmax.h"

NeuralNet::NeuralNet(NeuralNetworkParameter* parameters) : ComputationalGraph(parameters) {
    // Input Node
    auto* input = new MultiplicationNode();
    addInputNode(input);
    // First layer weights
    constexpr int numberOfInputUnitsWithBiased = 5;
    constexpr int numberOfHiddenUnitsInLayer1 = 4;
    auto randomEngine = default_random_engine(this->parameters->getSeed());
    auto* w1 = new MultiplicationNode(this->parameters->initializeWeights({numberOfInputUnitsWithBiased, numberOfHiddenUnitsInLayer1}, randomEngine));
    ComputationalNode* a1 = addEdge(input, w1);
    ComputationalNode* a1Sigmoid = addEdge(a1, new Sigmoid());
    ComputationalNode* a1SigmoidDropout = addEdge(a1Sigmoid, new Dropout(this->parameters->getDropout(), this->parameters->getSeed()), true);
    // Second layer weights
    constexpr int numberOfHiddenUnitsInLayer2 = 20;
    auto* w2 = new MultiplicationNode(this->parameters->initializeWeights({numberOfHiddenUnitsInLayer1 + 1, numberOfHiddenUnitsInLayer2}, randomEngine));
    ComputationalNode* a2 = addEdge(a1SigmoidDropout, w2);
    ComputationalNode* a2ELU = addEdge(a2, new ELU(3.0));
    ComputationalNode* a2ELUDropout = addEdge(a2ELU, new Dropout(this->parameters->getDropout(), this->parameters->getSeed()), true);
    // Output layer weights
    auto* w3 = new MultiplicationNode(this->parameters->initializeWeights({numberOfHiddenUnitsInLayer2 + 1, 3}, randomEngine));
    ComputationalNode* a3 = addEdge(a2ELUDropout, w3);
    ComputationalNode* classLabelNode = addLoss(addEdge(a3, new Softmax()));
    addInputNode(classLabelNode);
}

/**
 * Splits the iris dataset into a training and a test set.
 * @param trainSet Training set to be filled.
 * @param testSet Test set to be filled.
 */
void NeuralNet::createIrisDataset(vector<Tensor> &trainSet, vector<Tensor> &testSet) {
    for (int i = 0; i < 150; i++) {
        auto* inputData = new double[5];
        for (int j = 0; j < 5; j++) {
            inputData[j] = irisData[i][j];
        }
        Tensor input = Tensor(inputData, {5});
        if (i % 5 != 0) {
            trainSet.emplace_back(input);
        } else {
            testSet.emplace_back(input);
        }
    }
}

/**
 * Converts an instance into an input tensor by removing its class label.
 * @param instance Instance to be converted.
 * @return Input tensor of the instance.
 */
Tensor NeuralNet::createInputTensor(const Tensor& instance) {
    const int featureCount = instance.getShape()[0] - 1;
    auto* data = new double[featureCount];
    for (int i = 0; i < featureCount; i++) {
        data[i] = instance.getData()[i];
    }
    return Tensor(data, {1, featureCount});
}

/**
 * Converts a class label into a one hot encoded tensor.
 * @param classLabel Class label of the instance.
 * @return One hot encoded class label tensor.
 */
Tensor NeuralNet::setClassLabelNode(const int classLabel) {
    auto* data = new double[3]();
    data[classLabel] = 1.0;
    return Tensor(data, {1, 3});
}

void NeuralNet::train(vector<Tensor>& trainSet) {
    // Training
    for (int i = 0; i < parameters->getEpoch(); i++) {
        auto randomEngine = default_random_engine(parameters->getSeed());
        shuffle(trainSet, randomEngine);
        for (const auto& instance : trainSet) {
            getInputNode(0)->setValue(createInputTensor(instance));
            getInputNode(1)->setValue(setClassLabelNode(static_cast<int>(instance.getValue({instance.getShape()[0] - 1}))));
            forwardCalculation();
            backpropagation();
        }
        parameters->getOptimizer()->incrementEpoch();
    }
}

ClassificationPerformance NeuralNet::test(vector<Tensor>& testSet) {
    int count = 0, total = 0;
    for (const auto& instance : testSet) {
        getInputNode(0)->setValue(createInputTensor(instance));
        const int classLabel = static_cast<int>(predict()[0]);
        if (classLabel == static_cast<int>(instance.getValue({instance.getShape()[0] - 1}))) {
            count++;
        }
        total++;
    }
    return ClassificationPerformance((count + 0.0) / total);
}

/**
 * Returns the index of the class label with the maximum probability.
 * @param outputValue Output tensor of the graph.
 * @return A list containing the index of the predicted class label.
 */
vector<double> NeuralNet::getOutputValue(const Tensor& outputValue) {
    const int cols = outputValue.getShape()[1];
    const double* values = outputValue.getData();
    double maxValue = -1;
    int labelIndex = -1;
    for (int i = 0; i < cols; i++) {
        if (values[i] > maxValue) {
            maxValue = values[i];
            labelIndex = i;
        }
    }
    return {static_cast<double>(labelIndex)};
}
