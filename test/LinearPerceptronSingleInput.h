//
// Created by Olcay Taner YILDIZ on 30.01.2026.
//

#ifndef COMPUTATIONALGRAPH_LINEARPERCEPTRONSINGLEINPUT_H
#define COMPUTATIONALGRAPH_LINEARPERCEPTRONSINGLEINPUT_H
#include "../src/ComputationalGraph.h"


class LinearPerceptronSingleInput : public ComputationalGraph {
public:
    explicit LinearPerceptronSingleInput(NeuralNetworkParameter* parameters);
    void train(vector<Tensor>& trainSet) override;
    ClassificationPerformance test(vector<Tensor>& testSet) override;
protected:
    vector<double> getOutputValue(const Tensor& outputValue) override;
private:
    static Tensor createInputTensor(const Tensor& instance);
};


#endif //COMPUTATIONALGRAPH_LINEARPERCEPTRONSINGLEINPUT_H
