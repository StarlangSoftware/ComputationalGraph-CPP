//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "GELU.h"
#include "AdditionByConstant.h"
#include "MultiplyByConstant.h"
#include "Power.h"
#include "Tanh.h"
#include "../Node/FunctionNode.h"
#include "../Node/MultiplicationNode.h"
#include <cmath>

/**
 * Adds a computational graph structure implementing the GELU (Gaussian Error Linear Unit) activation function
 * to the provided input node. The structure consists of multiple intermediate nodes, including power,
 * multiplication, addition, and hyperbolic tangent operations.
 * @param inputNode The input computational node to which the GELU structure will be added.
 * @param isBiased Indicates whether the final GELU computation node should be biased.
 * @return The computational node representing the final step of the GELU activation function.
 */
ComputationalNode * GELU::addEdge(ComputationalNode *inputNode, const bool isBiased) {
    auto* power3 = new FunctionNode(false, new Power(3));
    inputNode->add(power3);
    auto* multiplyBy0_044715 = new FunctionNode(false, new MultiplyByConstant(0.044715));
    power3->add(multiplyBy0_044715);
    auto* additionNode = new ComputationalNode();
    inputNode->add(additionNode);
    multiplyBy0_044715->add(additionNode);
    auto* multiplyBySqrt2OverPi = new FunctionNode(false, new MultiplyByConstant(sqrt(2.0 / M_PI)));
    additionNode->add(multiplyBySqrt2OverPi);
    auto* tanhNode = new FunctionNode(false, new Tanh());
    multiplyBySqrt2OverPi->add(tanhNode);
    auto* add1 = new FunctionNode(false, new AdditionByConstant(1.0));
    tanhNode->add(add1);
    auto* multiplicationNode = new MultiplicationNode(false, false, true);
    inputNode->add(multiplicationNode);
    add1->add(multiplicationNode);
    auto* gelu = new FunctionNode(isBiased, new MultiplyByConstant(0.5));
    multiplicationNode->add(gelu);
    return gelu;
}
