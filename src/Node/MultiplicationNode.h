//
// Created by Olcay YILDIZ on 27.01.2026.
//

#ifndef COMPUTATIONALGRAPH_MULTIPLICATIONNODE_H
#define COMPUTATIONALGRAPH_MULTIPLICATIONNODE_H
#include "ComputationalNode.h"


class MultiplicationNode : public ComputationalNode {
private:
    bool hadamard = false;
    ComputationalNode* priorityNode = nullptr;
    bool priorityNull = true;
public:
    MultiplicationNode(bool learnable, bool isBiased, bool isHadamard);
    MultiplicationNode(bool learnable, bool isBiased, bool isHadamard, ComputationalNode* priorityNode);
    MultiplicationNode(bool learnable, bool isBiased, const Tensor& value, bool isHadamard);
    MultiplicationNode(bool learnable, const Tensor& value);
    explicit MultiplicationNode(const Tensor& value);
    MultiplicationNode(bool learnable, bool isBiased);
    MultiplicationNode();
    [[nodiscard]] bool isHadamard() const;
    [[nodiscard]] ComputationalNode* getPriorityNode() const;
    [[nodiscard]] bool isPriorityNull() const;
    [[nodiscard]] string to_string() const override;
};


#endif //COMPUTATIONALGRAPH_MULTIPLICATIONNODE_H
