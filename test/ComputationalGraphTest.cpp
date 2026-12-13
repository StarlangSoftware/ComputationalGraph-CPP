//
// Created by Olcay Taner YILDIZ on 30.01.2026.
//

#define CATCH_CONFIG_MAIN  // This tells Catch to provide a main() - only do this in one cpp file
#include "catch.hpp"

#include "DummyLoss.h"
#include "FeaturesGraph.h"
#include "LinearPerceptronSingleInput.h"
#include "NeuralNet.h"
#include "../src/Loss/CrossEntropyLoss.h"
#include "../src/Optimizer/AdamW.h"
#include "../src/Optimizer/StochasticGradientDescent.h"
#include "../src/Scheduler/ExponentialLR.h"

using namespace std;

TEST_CASE("ComputationalGraphTest-testLinearPerceptronSingleInput") {
    vector<Tensor> trainSet;
    auto* graph = new LinearPerceptronSingleInput(new NeuralNetworkParameter(1, 100, new StochasticGradientDescent(new ExponentialLR(0.1, 0.99)), new DummyLoss(), 0));
    graph->train(trainSet);
    delete graph;
}

TEST_CASE("ComputationalGraphTest-testNeuralNet") {
    vector<Tensor> trainSet;
    vector<Tensor> testSet;
    NeuralNet::createIrisDataset(trainSet, testSet);
    auto* graph = new NeuralNet(new NeuralNetworkParameter(1, 100, new AdamW(new ExponentialLR(0.0002, 0.99), 0.9, 0.999, 1e-10, 0.5), new CrossEntropyLoss(), 0));
    graph->train(trainSet);
    const ClassificationPerformance performance = graph->test(testSet);
    REQUIRE_THAT(performance.getAccuracy(), Catch::Matchers::WithinAbs(0.96, 0.01));
    delete graph;
}

TEST_CASE("ComputationalGraphTest-testFeatures") {
    vector<Tensor> trainSet;
    auto* graph = new FeaturesGraph(new NeuralNetworkParameter(1, 1, new StochasticGradientDescent(new ExponentialLR(0.1, 0.99)), new DummyLoss(), 0));
    graph->train(trainSet);
    const vector<double> output = graph->getOutput();
    const vector<double> expected = {2202.44, 2202.44, 2202.44, 2202.44, 973.64, 973.64, 973.64, 973.64};
    REQUIRE(expected.size() == output.size());
    for (int i = 0; i < expected.size(); i++) {
        REQUIRE_THAT(output[i], Catch::Matchers::WithinAbs(expected[i], 0.01));
    }
    delete graph;
}
