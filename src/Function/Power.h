//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_POWER_H
#define COMPUTATIONALGRAPH_POWER_H
#include "Function.h"

class Power : public Function {
private:
    int n;
public:
    explicit Power(int n);
    Power();
    [[nodiscard]] FunctionResults calculate(const Tensor &value) override;
    [[nodiscard]] Tensor derivative(const Tensor &value, const Tensor &backward) override;
};


#endif //COMPUTATIONALGRAPH_POWER_H
