//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_SILU_H
#define COMPUTATIONALGRAPH_SILU_H
#include "FunctionCombiner.h"

class SiLU : public FunctionCombiner {
private:
    double beta;
public:
    explicit SiLU(double beta);
    SiLU();
    ComputationalNode* addEdge(ComputationalNode* inputNode, bool isBiased) override;
};


#endif //COMPUTATIONALGRAPH_SILU_H
