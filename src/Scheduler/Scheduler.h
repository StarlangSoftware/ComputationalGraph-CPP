//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_SCHEDULER_H
#define COMPUTATIONALGRAPH_SCHEDULER_H
#include <cmath>

class Scheduler {
private:
    double initialLearningRate = NAN;
protected:
    [[nodiscard]] double getInitialLearningRate() const;
public:
    explicit Scheduler(double initialLearningRate);
    Scheduler();
    virtual ~Scheduler() = default;
    void setInitialLearningRate(double initialLearningRate);
    [[nodiscard]] virtual double call(int epoch) const = 0;
};


#endif //COMPUTATIONALGRAPH_SCHEDULER_H
