//
// Created by Olcay YILDIZ on 27.01.2026.
//

#ifndef COMPUTATIONALGRAPH_HEUNIFORMINITIALIZATION_H
#define COMPUTATIONALGRAPH_HEUNIFORMINITIALIZATION_H
#include "Initialization.h"


class HeUniformInitialization : public Initialization {
public:
    Tensor initialize(const int* shape, int shapeSize, default_random_engine& randomEngine) override;
};


#endif //COMPUTATIONALGRAPH_HEUNIFORMINITIALIZATION_H
