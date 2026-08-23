//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "MeanSquaredErrorLoss.h"
#include "../Function/DivideByDimensionSize.h"
#include "../Function/Negation.h"
#include "../Function/Power.h"
#include "../Node/FunctionNode.h"

/**
 * Adds a loss computation node to the computational graph based on the mean-squared error loss function.
 * This loss is calculated as the squared difference between the predicted output and the actual class labels,
 * averaged over the batch dimension.
 * @param inputNode The input node representing the predicted output values.
 * @param classLabelNode The node representing the actual class label values.
 * @param batchDimension which dimension of the input tensor represents the batch size.
 * @return A computational node that represents the final loss value normalized by the batch size.
 */
ComputationalNode * MeanSquaredErrorLoss::addLoss(ComputationalNode *inputNode, ComputationalNode *classLabelNode,
                                                  const int batchDimension) {
    auto* negatedY = new FunctionNode(false, new Negation());
    inputNode->add(negatedY);
    auto* yMinusNegatedY = new ComputationalNode();
    negatedY->add(yMinusNegatedY);
    classLabelNode->add(yMinusNegatedY);
    auto* newNode = new FunctionNode(false, new Power());
    yMinusNegatedY->add(newNode);
    auto* newNodeDivideByDimension = new FunctionNode(false, new DivideByDimensionSize(batchDimension));
    newNode->add(newNodeDivideByDimension);
    return newNodeDivideByDimension;
}
