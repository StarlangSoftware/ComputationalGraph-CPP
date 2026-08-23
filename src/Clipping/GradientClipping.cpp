//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#include "GradientClipping.h"
#include <stdexcept>

using namespace std;

GradientClipping::GradientClipping(const double factor) {
    if (factor <= 0) {
        throw invalid_argument("Factor must be positive");
    }
    this->factor = factor;
}

double GradientClipping::getFactor() const {
    return this->factor;
}
