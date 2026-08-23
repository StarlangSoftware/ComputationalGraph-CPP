//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_CLIPPINGBYNORM_H
#define COMPUTATIONALGRAPH_CLIPPINGBYNORM_H
#include "GradientClipping.h"

class ClippingByNorm : public GradientClipping {
public:
    explicit ClippingByNorm(double factor);
    [[nodiscard]] Tensor clip(const Tensor& backward) const override;
};


#endif //COMPUTATIONALGRAPH_CLIPPINGBYNORM_H
