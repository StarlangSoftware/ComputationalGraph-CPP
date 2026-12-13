//
// Created by Olcay YILDIZ on 27.01.2026.
//

#include "ComputationalNode.h"

/**
 * Initializes a ComputationalNode.
 * @param learnable Indicates whether the node is learnable (e.g., weights)
 * @param isBiased Indicates whether the node is biased
 * @param value The tensor value associated with the node
 */
ComputationalNode::ComputationalNode(const bool learnable, const bool isBiased, const Tensor& value) {
    this->nodeType = COMPUTATIONAL_NODE_TYPE;
    this->value = value;
    this->valueNull = false;
    this->learnable = learnable;
    this->biased = isBiased;
}

/**
 * Constructor overload for the nodes whose values are not known yet.
 * @param learnable Indicates whether the node is learnable (e.g., weights)
 * @param isBiased Indicates whether the node is biased
 */
ComputationalNode::ComputationalNode(const bool learnable, const bool isBiased) : ComputationalNode(learnable, isBiased, Tensor()) {
    this->valueNull = true;
}

/**
 * Constructor overload for a simple addition node.
 */
ComputationalNode::ComputationalNode() : ComputationalNode(false, false) {
}

/**
 * Adds the given node as a child of this node and this node as a parent of the given node.
 * @param child The node to be added as a child.
 */
void ComputationalNode::add(ComputationalNode *child) {
    this->children.emplace_back(child);
    child->parents.emplace_back(this);
}

ComputationalNode * ComputationalNode::getChild(const int index) const {
    return this->children[index];
}

ComputationalNode * ComputationalNode::getParent(const int index) const {
    return this->parents[index];
}

int ComputationalNode::childrenSize() const {
    return static_cast<int>(this->children.size());
}

int ComputationalNode::parentsSize() const {
    return static_cast<int>(this->parents.size());
}

bool ComputationalNode::isBiased() const{
    return this->biased;
}

const Tensor & ComputationalNode::getValue() const {
    return this->value;
}

void ComputationalNode::setValue(const Tensor& _value) {
    this->value = _value;
    this->valueNull = false;
}

void ComputationalNode::updateValue() {
    this->value = this->value.subtract(backward);
}

bool ComputationalNode::isLearnable() const {
    return this->learnable;
}

const Tensor & ComputationalNode::getBackward() const {
    return this->backward;
}

void ComputationalNode::setBackward(const Tensor &_backward) {
    this->backward = _backward;
    this->backwardNull = false;
}

bool ComputationalNode::isValueNull() const {
    return this->valueNull;
}

void ComputationalNode::setValueNull() {
    this->value = Tensor();
    this->valueNull = true;
}

void ComputationalNode::setBackwardNull() {
    this->backward = Tensor();
    this->backwardNull = true;
}

enum NodeType ComputationalNode::getNodeType() const {
    return this->nodeType;
}

bool ComputationalNode::isBackwardNull() const {
    return this->backwardNull;
}

/**
 * @return a string representation of the node.
 */
string ComputationalNode::to_string() const {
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
    return "Node(" + details + ")";
}

/**
 * Removes the bias term from the given tensor.
 * @param tensor for which the bias term needs to be removed.
 * @return Tensor without bias term.
 */
Tensor ComputationalNode::getBiasedPartial(const Tensor &tensor) {
    const int shapeSize = tensor.getShapeSize();
    auto* startIndexes = new int[shapeSize]();
    auto* endIndexes = new int[shapeSize];
    for (int i = 0; i < shapeSize; i++) {
        if (i == shapeSize - 1) {
            endIndexes[i] = tensor.getShape()[i] - 1;
        } else {
            endIndexes[i] = tensor.getShape()[i];
        }
    }
    Tensor result = tensor.partial(startIndexes, endIndexes);
    delete[] startIndexes;
    delete[] endIndexes;
    return result;
}
