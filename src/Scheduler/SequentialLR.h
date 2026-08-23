//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_SEQUENTIALLR_H
#define COMPUTATIONALGRAPH_SEQUENTIALLR_H
#include <string>
#include <vector>
#include "Scheduler.h"

using namespace std;

class SequentialLR : public Scheduler {
private:
    vector<Scheduler*> schedulers;
    vector<int> milestones;
    static void validate(const vector<Scheduler*>& schedulers, const vector<int>& milestones);
    [[nodiscard]] vector<int> helper(int epoch, int min, int max) const;
    [[nodiscard]] vector<int> getIndexes(int epoch) const;
public:
    SequentialLR(double initialLearningRate, const vector<Scheduler*>& schedulers, const vector<int>& milestones);
    ~SequentialLR() override;
    [[nodiscard]] double call(int epoch) const override;
};


#endif //COMPUTATIONALGRAPH_SEQUENTIALLR_H
