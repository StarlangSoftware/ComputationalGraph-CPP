//
// Created by Olcay Taner YILDIZ on 30.01.2026.
//

#include "LinearPerceptronSingleInput.h"
#include "../src/Function/Softmax.h"

LinearPerceptronSingleInput::LinearPerceptronSingleInput(NeuralNetworkParameter* parameters) : ComputationalGraph(parameters) {
}

Tensor LinearPerceptronSingleInput::createInputTensor(const Tensor &instance) {
    const int featureCount = instance.getShape()[0] - 1;
    auto* data = new double[featureCount];
    for (int i = 0; i < featureCount; i++) {
        data[i] = instance.getData()[i];
    }
    return Tensor(data, {1, featureCount});
}

void LinearPerceptronSingleInput::train(vector<Tensor>& trainSet) {
    auto* input = new MultiplicationNode(false, true, false);
    addInputNode(input);
    auto* w = new MultiplicationNode(Tensor({1.0, 1.0, 1.0, 1.0}, {2, 2}));
    ComputationalNode* a = addEdge(input, w, false);
    const Tensor dataTensor = Tensor({1.0, 1.0}, {2});
    input->setValue(createInputTensor(dataTensor));
    addLoss(addEdge(a, new Softmax(), false));
    forwardCalculation();
    backpropagation();
}

ClassificationPerformance LinearPerceptronSingleInput::test(vector<Tensor>& testSet) {
    return ClassificationPerformance(0.0);
}

vector<double> LinearPerceptronSingleInput::getOutputValue(const Tensor &outputValue) {
    return {};
}
