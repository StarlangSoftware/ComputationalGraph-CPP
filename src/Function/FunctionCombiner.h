//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_FUNCTIONCOMBINER_H
#define COMPUTATIONALGRAPH_FUNCTIONCOMBINER_H
#include "../Node/ComputationalNode.h"

/**
 * A function which is not calculated by a single node, but by a sub-graph consisting of multiple nodes.
 */
class FunctionCombiner {
public:
    virtual ~FunctionCombiner() = default;
    virtual ComputationalNode* addEdge(ComputationalNode* inputNode, bool isBiased) = 0;
};

#endif //COMPUTATIONALGRAPH_FUNCTIONCOMBINER_H
