//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_DIVIDEBYDIMENSIONSIZE_H
#define COMPUTATIONALGRAPH_DIVIDEBYDIMENSIONSIZE_H
#include "Function.h"

class DivideByDimensionSize : public Function {
private:
    int dimension;
public:
    explicit DivideByDimensionSize(int dimension);
    [[nodiscard]] FunctionResults calculate(const Tensor &value) override;
    [[nodiscard]] Tensor derivative(const Tensor &value, const Tensor &backward) override;
};


#endif //COMPUTATIONALGRAPH_DIVIDEBYDIMENSIONSIZE_H
