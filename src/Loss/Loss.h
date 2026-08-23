//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_LOSS_H
#define COMPUTATIONALGRAPH_LOSS_H
#include "../Node/ComputationalNode.h"

class Loss {
public:
    virtual ~Loss() = default;
    virtual ComputationalNode* addLoss(ComputationalNode* inputNode, ComputationalNode* classLabelNode, int batchDimension) = 0;
};


#endif //COMPUTATIONALGRAPH_LOSS_H
