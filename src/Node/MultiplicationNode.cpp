//
// Created by Olcay YILDIZ on 27.01.2026.
//

#include "MultiplicationNode.h"

MultiplicationNode::MultiplicationNode(const bool learnable, const bool isBiased, const bool isHadamard) : ComputationalNode(learnable, isBiased){
    this->hadamard = isHadamard;
    this->nodeType = MULTIPLICATION_NODE_TYPE;
}

MultiplicationNode::MultiplicationNode(const bool learnable, const bool isBiased, const bool isHadamard, ComputationalNode* priorityNode) : ComputationalNode(learnable, isBiased){
    this->hadamard = isHadamard;
    this->priorityNode = priorityNode;
    this->priorityNull = false;
    this->nodeType = MULTIPLICATION_NODE_TYPE;
}

MultiplicationNode::MultiplicationNode(const bool learnable, const bool isBiased, const Tensor& value, const bool isHadamard) : ComputationalNode(learnable, isBiased, value){
    this->hadamard = isHadamard;
    this->nodeType = MULTIPLICATION_NODE_TYPE;
}

MultiplicationNode::MultiplicationNode(const bool learnable, const Tensor& value) : ComputationalNode(learnable, false, value){
    this->hadamard = false;
    this->nodeType = MULTIPLICATION_NODE_TYPE;
}

MultiplicationNode::MultiplicationNode(const Tensor& value) : ComputationalNode(true, false, value){
    this->hadamard = false;
    this->nodeType = MULTIPLICATION_NODE_TYPE;
}

MultiplicationNode::MultiplicationNode(const bool learnable, const bool isBiased) : ComputationalNode(learnable, isBiased){
    this->hadamard = false;
    this->nodeType = MULTIPLICATION_NODE_TYPE;
}

MultiplicationNode::MultiplicationNode() : ComputationalNode(false, true){
    this->hadamard = false;
    this->nodeType = MULTIPLICATION_NODE_TYPE;
}

bool MultiplicationNode::isHadamard() const {
    return this->hadamard;
}

ComputationalNode* MultiplicationNode::getPriorityNode() const {
    return this->priorityNode;
}

bool MultiplicationNode::isPriorityNull() const {
    return this->priorityNull;
}

/**
 * @return a string representation of the node.
 */
string MultiplicationNode::to_string() const {
    string details;
    if (!this->valueNull) {
        details += "Value Shape: [" + std::to_string(this->value.getShape()[0]);
        for (int i = 1; i < this->value.getShapeSize(); i++) {
            details += ", " + std::to_string(this->value.getShape()[i]);
        }
        details += "], ";
    }
    details += "is learnable: " + string(this->learnable ? "true" : "false");
    details += ", is biased: " + string(this->biased ? "true" : "false");
    return "MultiplicationNode(" + details + ")";
}
