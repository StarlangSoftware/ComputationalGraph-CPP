//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "CrossEntropyLoss.h"
#include "../Function/DivideByDimensionSize.h"
#include "../Function/Logarithm.h"
#include "../Function/Negation.h"
#include "../Node/FunctionNode.h"
#include "../Node/MultiplicationNode.h"

/**
 * Adds a cross-entropy loss calculation to the computational graph.
 * This involves applying a logarithm to the predicted probabilities, multiplying the result with the class
 * label distributions, and normalizing by the batch dimension size.
 * @param inputNode The computational node representing the predicted probabilities or model outputs.
 * @param classLabelNode The computational node representing the true class labels.
 * @param batchDimension which dimension of the input tensor represents the batch size.
 * @return A computational node representing the result of the cross-entropy loss computation.
 */
ComputationalNode * CrossEntropyLoss::addLoss(ComputationalNode *inputNode, ComputationalNode *classLabelNode,
                                              const int batchDimension) {
    auto* logy = new FunctionNode(false, new Logarithm());
    inputNode->add(logy);
    auto* ylogy = new MultiplicationNode(false, false, true);
    classLabelNode->add(ylogy);
    logy->add(ylogy);
    auto* ylogyDivideByDimension = new FunctionNode(false, new DivideByDimensionSize(batchDimension));
    ylogy->add(ylogyDivideByDimension);
    auto* negatedYlogyDivideByDimension = new FunctionNode(false, new Negation());
    ylogyDivideByDimension->add(negatedYlogyDivideByDimension);
    return negatedYlogyDivideByDimension;
}
