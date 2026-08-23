//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_TANHSHRINK_H
#define COMPUTATIONALGRAPH_TANHSHRINK_H
#include "FunctionCombiner.h"

class TanhShrink : public FunctionCombiner {
public:
    ComputationalNode* addEdge(ComputationalNode* inputNode, bool isBiased) override;
};


#endif //COMPUTATIONALGRAPH_TANHSHRINK_H
