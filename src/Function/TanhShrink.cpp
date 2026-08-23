//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "TanhShrink.h"
#include "Negation.h"
#include "Tanh.h"
#include "../Node/FunctionNode.h"

/**
 * Adds computational edges to the given input node, creating a series of linked nodes that combine the
 * Negation, Tanh, and Addition operations. This ultimately constructs the TanhShrink activation function.
 * @param inputNode The source computational node to which the TanhShrink activation function is added.
 * @param isBiased Determines whether the resulting computational node is biased.
 * @return The final ComputationalNode representing TanhShrink activation function.
 */
ComputationalNode * TanhShrink::addEdge(ComputationalNode *inputNode, const bool isBiased) {
    auto* tanhNode = new FunctionNode(false, new Tanh());
    inputNode->add(tanhNode);
    auto* negativeTanh = new FunctionNode(false, new Negation());
    tanhNode->add(negativeTanh);
    auto* tanhShrink = new ComputationalNode(false, isBiased);
    inputNode->add(tanhShrink);
    negativeTanh->add(tanhShrink);
    return tanhShrink;
}
