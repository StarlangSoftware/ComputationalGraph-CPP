//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_STEPLR_H
#define COMPUTATIONALGRAPH_STEPLR_H
#include "ExponentialLR.h"

class StepLR : public ExponentialLR {
private:
    int stepSize;
public:
    StepLR(double initialLearningRate, double etaDecrease, int stepSize);
    StepLR(double etaDecrease, int stepSize);
    [[nodiscard]] double call(int epoch) const override;
};


#endif //COMPUTATIONALGRAPH_STEPLR_H
