//
// Created by Yiğit Demirşan on 11.03.2025.
//
#ifndef FUNCTION_H
#define FUNCTION_H

#include <Tensor.h>

#include "FunctionResults.h"

class Function {
public:
    virtual ~Function() = default;
    [[nodiscard]] virtual FunctionResults calculate(const Tensor& value) = 0;
    [[nodiscard]] virtual Tensor derivative(const Tensor& value, const Tensor& backward) = 0;
};

#endif // FUNCTION_H
