//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_FUNCTIONNODE_H
#define COMPUTATIONALGRAPH_FUNCTIONNODE_H
#include "ComputationalNode.h"
#include "../Function/Function.h"

class FunctionNode : public ComputationalNode {
private:
    Function* function;
    Tensor context;
    bool contextNull = true;
public:
    FunctionNode(bool isBiased, Function* function);
    FunctionNode(bool learnable, bool isBiased, Function* function);
    ~FunctionNode() override;
    [[nodiscard]] Function* getFunction() const;
    [[nodiscard]] bool isDropout() const;
    void calculate(const Tensor& input);
    [[nodiscard]] Tensor derivative() const;
    [[nodiscard]] string to_string() const override;
};


#endif //COMPUTATIONALGRAPH_FUNCTIONNODE_H
