//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "DummyLoss.h"
#include "../src/Function/Negation.h"
#include "../src/Node/FunctionNode.h"

ComputationalNode * DummyLoss::addLoss(ComputationalNode *inputNode, ComputationalNode *classLabelNode,
                                       const int batchDimension) {
    auto* negated = new FunctionNode(false, new Negation());
    inputNode->add(negated);
    return negated;
}
