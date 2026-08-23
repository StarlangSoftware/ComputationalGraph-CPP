//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_EXPONENTIALLR_H
#define COMPUTATIONALGRAPH_EXPONENTIALLR_H
#include "Scheduler.h"

class ExponentialLR : public Scheduler {
protected:
    double etaDecrease;
public:
    ExponentialLR(double initialLearningRate, double etaDecrease);
    explicit ExponentialLR(double etaDecrease);
    [[nodiscard]] double call(int epoch) const override;
};


#endif //COMPUTATIONALGRAPH_EXPONENTIALLR_H
