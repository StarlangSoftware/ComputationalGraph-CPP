//
// Created by Olcay YILDIZ on 27.01.2026.
//

#ifndef COMPUTATIONALGRAPH_RANDOMINITIALIZATION_H
#define COMPUTATIONALGRAPH_RANDOMINITIALIZATION_H
#include "Initialization.h"


class RandomInitialization : public Initialization {
public:
    Tensor initialize(const int* shape, int shapeSize, default_random_engine& randomEngine) override;
};


#endif //COMPUTATIONALGRAPH_RANDOMINITIALIZATION_H
