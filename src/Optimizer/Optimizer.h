//
// Created by Olcay YILDIZ on 27.01.2026.
//

#ifndef COMPUTATIONALGRAPH_OPTIMIZER_H
#define COMPUTATIONALGRAPH_OPTIMIZER_H
#include <set>
#include <vector>

#include "../Clipping/GradientClipping.h"
#include "../Node/ComputationalNode.h"
#include "../Scheduler/Scheduler.h"

class Optimizer {
private:
    Scheduler* scheduler;
    GradientClipping* gradientClipping;
    int epoch;
    static int broadcast(const ComputationalNode* node);
    void updateRecursive(set<ComputationalNode*>& visited, ComputationalNode* node);
protected:
    virtual void setGradients(ComputationalNode* node) = 0;
    [[nodiscard]] double getLearningRate() const;
public:
    Optimizer(Scheduler* scheduler, GradientClipping* gradientClipping);
    explicit Optimizer(Scheduler* scheduler);
    virtual ~Optimizer();
    void incrementEpoch();
    virtual void updateValues(const vector<ComputationalNode*>& leafNodes);
};


#endif //COMPUTATIONALGRAPH_OPTIMIZER_H
