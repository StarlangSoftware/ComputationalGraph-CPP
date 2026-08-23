//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "MeanBiasError.h"
#include "../Function/DivideByDimensionSize.h"
#include "../Function/Negation.h"
#include "../Node/FunctionNode.h"

/**
 * Adds a loss computation node to the computational graph based on input and class label nodes.
 * The method incorporates operations including negation, subtraction, and scaling by the batch dimension.
 * @param inputNode The computational node representing the model's predictions.
 * @param classLabelNode The computational node representing the true class labels.
 * @param batchDimension The size of the batch, used for scaling the loss value.
 * @return The computational node that represents the resultant loss value divided by the batch dimension.
 */
ComputationalNode * MeanBiasError::addLoss(ComputationalNode *inputNode, ComputationalNode *classLabelNode,
                                           const int batchDimension) {
    auto* negatedY = new FunctionNode(false, new Negation());
    inputNode->add(negatedY);
    auto* yMinusNegatedY = new ComputationalNode();
    negatedY->add(yMinusNegatedY);
    classLabelNode->add(yMinusNegatedY);
    auto* newNodeDivideByDimension = new FunctionNode(false, new DivideByDimensionSize(batchDimension));
    yMinusNegatedY->add(newNodeDivideByDimension);
    return newNodeDivideByDimension;
}
