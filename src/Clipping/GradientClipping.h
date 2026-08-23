//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_GRADIENTCLIPPING_H
#define COMPUTATIONALGRAPH_GRADIENTCLIPPING_H
#include <Tensor.h>

class GradientClipping {
private:
    double factor;
protected:
    [[nodiscard]] double getFactor() const;
public:
    explicit GradientClipping(double factor);
    virtual ~GradientClipping() = default;
    [[nodiscard]] virtual Tensor clip(const Tensor& backward) const = 0;
};


#endif //COMPUTATIONALGRAPH_GRADIENTCLIPPING_H
