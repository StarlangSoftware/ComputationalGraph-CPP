//
// Created by Olcay YILDIZ on 27.01.2026.
//

#ifndef COMPUTATIONALGRAPH_UNIFORMXAVIERINITIALIZATION_H
#define COMPUTATIONALGRAPH_UNIFORMXAVIERINITIALIZATION_H
#include "Initialization.h"


class UniformXavierInitialization : public Initialization {
public:
    Tensor initialize(const int* shape, int shapeSize, default_random_engine& randomEngine) override;
};


#endif //COMPUTATIONALGRAPH_UNIFORMXAVIERINITIALIZATION_H
