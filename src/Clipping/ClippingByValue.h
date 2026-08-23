//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_CLIPPINGBYVALUE_H
#define COMPUTATIONALGRAPH_CLIPPINGBYVALUE_H
#include "GradientClipping.h"

class ClippingByValue : public GradientClipping {
public:
    explicit ClippingByValue(double factor);
    [[nodiscard]] Tensor clip(const Tensor& backward) const override;
};


#endif //COMPUTATIONALGRAPH_CLIPPINGBYVALUE_H
