//
// Created by Olcay YILDIZ on 28.01.2026.
//

#ifndef COMPUTATIONALGRAPH_ADAM_H
#define COMPUTATIONALGRAPH_ADAM_H
#include "SGDMomentum.h"


class Adam : public SGDMomentum{
public:
    Adam(Scheduler* scheduler, double beta1, double beta2, double epsilon);
    Adam(Scheduler* scheduler, double beta1, double beta2, double epsilon, GradientClipping* gradientClipping);
    ~Adam() override;
    void updateValues(const vector<ComputationalNode*>& leafNodes) override;
protected:
    double* calculate(const ComputationalNode* node);
    void setGradients(ComputationalNode* node) override;
private:
    map<ComputationalNode*, double*> momentumMap;
    double beta2;
    double epsilon;
    double currentBeta1;
    double currentBeta2;
};


#endif //COMPUTATIONALGRAPH_ADAM_H
