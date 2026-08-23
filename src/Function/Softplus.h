//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_SOFTPLUS_H
#define COMPUTATIONALGRAPH_SOFTPLUS_H
#include "Function.h"

class Softplus : public Function {
public:
    [[nodiscard]] FunctionResults calculate(const Tensor &value) override;
    [[nodiscard]] Tensor derivative(const Tensor &value, const Tensor &backward) override;
};


#endif //COMPUTATIONALGRAPH_SOFTPLUS_H
