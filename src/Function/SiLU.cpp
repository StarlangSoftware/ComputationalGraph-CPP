//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "SiLU.h"
#include "MultiplyByConstant.h"
#include "Sigmoid.h"
#include "../Node/FunctionNode.h"
#include "../Node/MultiplicationNode.h"

SiLU::SiLU(const double beta) {
    this->beta = beta;
}

SiLU::SiLU() : SiLU(1.0) {
}

/**
 * Adds edges to the computational graph by combining the input node with other computational nodes to
 * implement a SiLU activation function.
 * @param inputNode The input computational node to which the edge is added.
 * @param isBiased Indicates whether the resulting multiplication node is biased.
 * @return The computational node representing the resulting SiLU activation function.
 */
ComputationalNode * SiLU::addEdge(ComputationalNode *inputNode, const bool isBiased) {
    auto* sigmoid = new FunctionNode(false, new Sigmoid());
    if (beta != 1.0) {
        auto* multiplyWithBeta = new FunctionNode(false, new MultiplyByConstant(beta));
        inputNode->add(multiplyWithBeta);
        multiplyWithBeta->add(sigmoid);
    } else {
        inputNode->add(sigmoid);
    }
    auto* silu = new MultiplicationNode(false, isBiased, true);
    sigmoid->add(silu);
    inputNode->add(silu);
    return silu;
}
