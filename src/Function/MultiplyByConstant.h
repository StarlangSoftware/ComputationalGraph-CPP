//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_MULTIPLYBYCONSTANT_H
#define COMPUTATIONALGRAPH_MULTIPLYBYCONSTANT_H
#include "Function.h"

class MultiplyByConstant : public Function {
private:
    double constant;
public:
    explicit MultiplyByConstant(double constant);
    [[nodiscard]] FunctionResults calculate(const Tensor &tensor) override;
    [[nodiscard]] Tensor derivative(const Tensor &value, const Tensor &backward) override;
};


#endif //COMPUTATIONALGRAPH_MULTIPLYBYCONSTANT_H
