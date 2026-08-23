//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_ADDITIONBYCONSTANT_H
#define COMPUTATIONALGRAPH_ADDITIONBYCONSTANT_H
#include "Function.h"

class AdditionByConstant : public Function {
private:
    double constant;
public:
    explicit AdditionByConstant(double constant);
    [[nodiscard]] FunctionResults calculate(const Tensor &tensor) override;
    [[nodiscard]] Tensor derivative(const Tensor &value, const Tensor &backward) override;
};


#endif //COMPUTATIONALGRAPH_ADDITIONBYCONSTANT_H
