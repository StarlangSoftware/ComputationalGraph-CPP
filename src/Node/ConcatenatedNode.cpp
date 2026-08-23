//
// Created by Olcay YILDIZ on 27.01.2026.
//

#include "ConcatenatedNode.h"

ConcatenatedNode::ConcatenatedNode(const int dimension) : ComputationalNode(false, false) {
    this->nodeType = CONCATENATED_NODE_TYPE;
    this->dimension = dimension;
}

int ConcatenatedNode::getDimension() const {
    return this->dimension;
}

int ConcatenatedNode::getIndex(ComputationalNode* node) const {
    return this->indexMap.at(node);
}

void ConcatenatedNode::addNode(ComputationalNode* node) {
    this->indexMap[node] = static_cast<int>(this->indexMap.size());
}
