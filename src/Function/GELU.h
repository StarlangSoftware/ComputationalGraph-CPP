//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_GELU_H
#define COMPUTATIONALGRAPH_GELU_H
#include "FunctionCombiner.h"

class GELU : public FunctionCombiner {
public:
    ComputationalNode* addEdge(ComputationalNode* inputNode, bool isBiased) override;
};


#endif //COMPUTATIONALGRAPH_GELU_H
