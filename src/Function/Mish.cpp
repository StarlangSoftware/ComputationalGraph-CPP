//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "Mish.h"
#include "Softplus.h"
#include "Tanh.h"
#include "../Node/FunctionNode.h"
#include "../Node/MultiplicationNode.h"

/**
 * Adds computational edges to the given input node, creating a series of linked nodes that combine the
 * Softplus, Tanh, and Multiplication operations. This ultimately constructs the Mish activation function.
 * @param inputNode The source computational node to which the Mish activation function is added.
 * @param isBiased Determines whether the resulting multiplication node is biased.
 * @return The final ComputationalNode representing the Mish activation function.
 */
ComputationalNode * Mish::addEdge(ComputationalNode *inputNode, const bool isBiased) {
    auto* softplus = new FunctionNode(false, new Softplus());
    inputNode->add(softplus);
    auto* tanhNode = new FunctionNode(false, new Tanh());
    softplus->add(tanhNode);
    auto* mish = new MultiplicationNode(false, isBiased, true);
    inputNode->add(mish);
    tanhNode->add(mish);
    return mish;
}
