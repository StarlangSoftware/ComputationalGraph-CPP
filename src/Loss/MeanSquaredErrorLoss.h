//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_MEANSQUAREDERRORLOSS_H
#define COMPUTATIONALGRAPH_MEANSQUAREDERRORLOSS_H
#include "Loss.h"

class MeanSquaredErrorLoss : public Loss {
public:
    ComputationalNode* addLoss(ComputationalNode* inputNode, ComputationalNode* classLabelNode, int batchDimension) override;
};


#endif //COMPUTATIONALGRAPH_MEANSQUAREDERRORLOSS_H
