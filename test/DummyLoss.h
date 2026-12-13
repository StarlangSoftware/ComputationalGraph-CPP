//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_DUMMYLOSS_H
#define COMPUTATIONALGRAPH_DUMMYLOSS_H
#include "../src/Loss/Loss.h"

/**
 * A loss function which uses the negation of the output node as the loss node.
 */
class DummyLoss : public Loss {
public:
    ComputationalNode* addLoss(ComputationalNode* inputNode, ComputationalNode* classLabelNode, int batchDimension) override;
};


#endif //COMPUTATIONALGRAPH_DUMMYLOSS_H
