//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "DummyLoss.h"

ComputationalNode * DummyLoss::addLoss(ComputationalNode *inputNode, ComputationalNode *classLabelNode,
                                       const int batchDimension) {
    return inputNode;
}
