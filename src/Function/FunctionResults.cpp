//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "FunctionResults.h"

/**
 * Stores the output of a function with the context needed while calculating its derivative.
 * @param output Output of the function.
 * @param context Values needed while calculating the derivative of the function.
 */
FunctionResults::FunctionResults(const Tensor &output, const Tensor &context) : output(output), context(context) {
    this->contextNull = false;
}

/**
 * Stores the output of a function which does not need any context while calculating its derivative.
 * @param output Output of the function.
 */
FunctionResults::FunctionResults(const Tensor &output) : output(output) {
    this->contextNull = true;
}

const Tensor & FunctionResults::getOutput() const {
    return this->output;
}

const Tensor & FunctionResults::getContext() const {
    return this->context;
}

bool FunctionResults::isContextNull() const {
    return this->contextNull;
}
