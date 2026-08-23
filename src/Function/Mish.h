//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_MISH_H
#define COMPUTATIONALGRAPH_MISH_H
#include "FunctionCombiner.h"

class Mish : public FunctionCombiner {
public:
    ComputationalNode* addEdge(ComputationalNode* inputNode, bool isBiased) override;
};


#endif //COMPUTATIONALGRAPH_MISH_H
