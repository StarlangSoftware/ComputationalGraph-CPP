//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_COSINEANNEALINGLR_H
#define COMPUTATIONALGRAPH_COSINEANNEALINGLR_H
#include "Scheduler.h"

class CosineAnnealingLR : public Scheduler {
private:
    double etaMin;
    double tMax;
public:
    CosineAnnealingLR(double initialLearningRate, double etaMin, double tMax);
    CosineAnnealingLR(double etaMin, double tMax);
    [[nodiscard]] double call(int epoch) const override;
};


#endif //COMPUTATIONALGRAPH_COSINEANNEALINGLR_H
