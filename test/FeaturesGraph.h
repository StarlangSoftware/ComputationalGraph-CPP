//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_FEATURESGRAPH_H
#define COMPUTATIONALGRAPH_FEATURESGRAPH_H
#include "../src/ComputationalGraph.h"

/**
 * A graph which concatenates the outputs of multiple multiplication nodes.
 */
class FeaturesGraph : public ComputationalGraph {
private:
    vector<double> output;
public:
    explicit FeaturesGraph(NeuralNetworkParameter* parameters);
    void train(vector<Tensor>& trainSet) override;
    ClassificationPerformance test(vector<Tensor>& testSet) override;
    [[nodiscard]] vector<double> getOutput() const;
protected:
    vector<double> getOutputValue(const Tensor& outputValue) override;
};


#endif //COMPUTATIONALGRAPH_FEATURESGRAPH_H
