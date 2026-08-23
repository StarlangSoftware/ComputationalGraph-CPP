//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "FunctionNode.h"
#include "../Function/Dropout.h"
/**
 * Initializes a node which calculates the given function.
 * @param isBiased Indicates whether the node is biased.
 * @param function The function calculated by this node.
 */
FunctionNode::FunctionNode(const bool isBiased, Function *function) : ComputationalNode(false, isBiased) {
    this->nodeType = FUNCTION_NODE_TYPE;
    this->function = function;
}

/**
 * Initializes a node which calculates the given function.
 * @param learnable Indicates whether the node is learnable.
 * @param isBiased Indicates whether the node is biased.
 * @param function The function calculated by this node.
 */
FunctionNode::FunctionNode(const bool learnable, const bool isBiased, Function *function) : ComputationalNode(learnable, isBiased) {
    this->nodeType = FUNCTION_NODE_TYPE;
    this->function = function;
}

FunctionNode::~FunctionNode() {
    delete this->function;
}

Function * FunctionNode::getFunction() const {
    return this->function;
}

bool FunctionNode::isDropout() const {
    return dynamic_cast<Dropout *>(this->function);
}

/**
 * Calculates the function for the given input and stores the output as the value of this node.
 * @param input Input tensor of the function.
 */
void FunctionNode::calculate(const Tensor &input) {
    FunctionResults results = this->function->calculate(input);
    this->setValue(results.getOutput());
    if (!results.isContextNull()) {
        this->context = results.getContext();
        this->contextNull = false;
    }
}

/**
 * Calculates the derivative of the function calculated by this node.
 * @return Gradient value of this node.
 */
Tensor FunctionNode::derivative() const {
    Tensor backwardValue;
    if (this->biased) {
        backwardValue = getBiasedPartial(this->backward);
    } else {
        backwardValue = this->backward;
    }
    if (!this->contextNull) {
        return this->function->derivative(this->context, backwardValue);
    }
    Tensor currentValue;
    if (this->biased) {
        currentValue = getBiasedPartial(this->value);
    } else {
        currentValue = this->value;
    }
    return this->function->derivative(currentValue, backwardValue);
}

/**
 * @return a string representation of the node.
 */
string FunctionNode::to_string() const {
    string details;
    if (!this->valueNull) {
        details += "Value Shape: [" + std::to_string(this->value.getShape()[0]);
        for (int i = 1; i < this->value.getShapeSize(); i++) {
            details += ", " + std::to_string(this->value.getShape()[i]);
        }
        details += "], ";
    }
    details += "is biased: " + string(this->biased ? "true" : "false");
    return "FunctionNode(" + details + ")";
}
