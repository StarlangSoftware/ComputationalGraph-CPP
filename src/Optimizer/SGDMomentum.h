//
// Created by Olcay YILDIZ on 28.01.2026.
//

#ifndef COMPUTATIONALGRAPH_SGDMOMENTUM_H
#define COMPUTATIONALGRAPH_SGDMOMENTUM_H
#include <map>
#include "Optimizer.h"


class SGDMomentum : public Optimizer{
protected:
    map<ComputationalNode*, double*> velocityMap;
    double momentum;
    void setGradients(ComputationalNode* node) override;
public:
    SGDMomentum(Scheduler* scheduler, double momentum);
    SGDMomentum(Scheduler* scheduler, double momentum, GradientClipping* gradientClipping);
    ~SGDMomentum() override;
};


#endif //COMPUTATIONALGRAPH_SGDMOMENTUM_H
