//
// Created by Olcay Taner YILDIZ on 10.04.2025.
//

#ifndef COMPUTATIONAL_GRAPH_WITH_TENSOR_H
#define COMPUTATIONAL_GRAPH_WITH_TENSOR_H

#include <deque>
#include <map>
#include <random>
#include <set>
#include <vector>

#include "NeuralNetworkParameter.h"
#include "Tensor.h"
#include "Function/Function.h"
#include "Function/FunctionCombiner.h"
#include "Node/ComputationalNode.h"
#include "Node/MultiplicationNode.h"
#include "Performance/ClassificationPerformance.h"

using namespace std;

class ComputationalGraph {
private:
    ComputationalNode* outputNode = nullptr;
    vector<ComputationalNode*> inputNodes;
    vector<ComputationalNode*> leafNodes;
    set<ComputationalNode*> nodes;
    vector<FunctionCombiner*> functionCombiners;
    void registerNode(ComputationalNode* node);
    deque<ComputationalNode*> sortRecursive(ComputationalNode* node, set<ComputationalNode*>& visited);
    deque<ComputationalNode*> topologicalSort();
    void clearRecursive(set<ComputationalNode*>& visited, ComputationalNode* node);
    void clear();
    static void transposeAxes(int length, int* axes);
    static Tensor calculateDerivative(ComputationalNode* node, ComputationalNode* child);
    static Tensor sumToShape(Tensor gradient, const int* v);
    static void getBiased(ComputationalNode* tensor);
    vector<double> forwardCalculation(bool isTraining);

public:
    explicit ComputationalGraph(NeuralNetworkParameter* parameters);
    virtual ~ComputationalGraph();

    /**
     * Trains the computational graph using the given training set.
     * @param trainSet The training set.
     */
    virtual void train(vector<Tensor>& trainSet) = 0;

    /**
     * Tests the computational graph on the given test set.
     * @param testSet The test set.
     * @return The classification performance of the computational graph on the test set.
     */
    virtual ClassificationPerformance test(vector<Tensor>& testSet) = 0;

protected:
    NeuralNetworkParameter* parameters;

    /**
     * Computes the output values for a given tensor in the computational graph.
     * @param outputValue The tensor from which output values are to be computed.
     * @return A list of double values representing the computed output of the tensor.
     */
    virtual vector<double> getOutputValue(const Tensor& outputValue) = 0;

    static void shuffle(vector<Tensor>& tensors, default_random_engine& randomEngine);
    void addInputNode(ComputationalNode* node);
    [[nodiscard]] ComputationalNode* getInputNode(int index) const;
    [[nodiscard]] int inputNodeCount() const;
    ComputationalNode* addEdge(ComputationalNode* first, Function* second, bool isBiased = false);
    ComputationalNode* addEdge(ComputationalNode* first, FunctionCombiner* second, bool isBiased = false);
    ComputationalNode* addEdge(ComputationalNode* first, MultiplicationNode* second, bool isBiased = false);
    ComputationalNode* addEdge(ComputationalNode* first, ComputationalNode* second, bool isBiased, bool isHadamard);
    ComputationalNode* addAdditionEdge(ComputationalNode* first, ComputationalNode* second, bool isBiased);
    ComputationalNode* concatEdges(const vector<ComputationalNode*>& nodes, int dimension);
    ComputationalNode* addLoss(ComputationalNode* outputNode);
    void backpropagation();
    vector<double> predict();
    vector<double> forwardCalculation();
};


#endif // COMPUTATIONAL_GRAPH_WITH_TENSOR_H
