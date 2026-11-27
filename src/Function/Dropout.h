//
// Created by Olcay YILDIZ on 26.01.2026.
//

#ifndef COMPUTATIONALGRAPH_DROPOUT_H
#define COMPUTATIONALGRAPH_DROPOUT_H
#include <cstdint>
#include "Function.h"

class Dropout : public Function {
private:
    double p;
    long long seed;
    static uint64_t mix(uint64_t z);
public:
    Dropout(double p, long long seed);
    [[nodiscard]] FunctionResults calculate(const Tensor &value) override;
    [[nodiscard]] Tensor derivative(const Tensor &value, const Tensor &backward) override;
};


#endif //COMPUTATIONALGRAPH_DROPOUT_H
