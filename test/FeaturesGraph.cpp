//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "FeaturesGraph.h"

FeaturesGraph::FeaturesGraph(NeuralNetworkParameter *parameters) : ComputationalGraph(parameters) {
}

void FeaturesGraph::train(vector<Tensor>& trainSet) {
    auto* input = new MultiplicationNode(false, false);
    addInputNode(input);
    input->setValue(Tensor({1.0, 2.0, 3.0, 4.0}, {2, 1, 2}));
    vector<ComputationalNode*> nodes;
    for (int i = 0; i < 4; i++) {
        auto* w = new MultiplicationNode(Tensor({6.0, 5.0, 4.0, 3.0, 2.0, 1.0}, {1, 2, 3}));
        nodes.emplace_back(addEdge(input, w));
    }
    ComputationalNode* c = concatEdges(nodes, 1);
    auto* w = new MultiplicationNode(Tensor({6.0, 5.0, 1.0}, {1, 3, 1}));
    addLoss(addEdge(c, w));
    forwardCalculation();
    backpropagation();
    input->setValue(Tensor({4.0, 3.0, 2.0, 1.0}, {2, 1, 2}));
    output = forwardCalculation();
}

vector<double> FeaturesGraph::getOutput() const {
    return output;
}

ClassificationPerformance FeaturesGraph::test(vector<Tensor>& testSet) {
    return ClassificationPerformance(0.0);
}

vector<double> FeaturesGraph::getOutputValue(const Tensor &outputValue) {
    const double* values = outputValue.getData();
    return {values, values + outputValue.getSize()};
}
