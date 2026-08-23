//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_CROSSENTROPYLOSS_H
#define COMPUTATIONALGRAPH_CROSSENTROPYLOSS_H
#include "Loss.h"

class CrossEntropyLoss : public Loss {
public:
    ComputationalNode* addLoss(ComputationalNode* inputNode, ComputationalNode* classLabelNode, int batchDimension) override;
};


#endif //COMPUTATIONALGRAPH_CROSSENTROPYLOSS_H
