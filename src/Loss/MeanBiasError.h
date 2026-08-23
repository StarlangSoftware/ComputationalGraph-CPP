//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_MEANBIASERROR_H
#define COMPUTATIONALGRAPH_MEANBIASERROR_H
#include "Loss.h"

class MeanBiasError : public Loss {
public:
    ComputationalNode* addLoss(ComputationalNode* inputNode, ComputationalNode* classLabelNode, int batchDimension) override;
};


#endif //COMPUTATIONALGRAPH_MEANBIASERROR_H
