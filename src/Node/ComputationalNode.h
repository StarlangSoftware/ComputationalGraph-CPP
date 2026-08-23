//
// Created by Olcay YILDIZ on 27.01.2026.
//

#ifndef COMPUTATIONALGRAPH_COMPUTATIONALNODE_H
#define COMPUTATIONALGRAPH_COMPUTATIONALNODE_H
#include <string>
#include <vector>
#include <Tensor.h>

using namespace std;

enum NodeType {
    COMPUTATIONAL_NODE_TYPE,
    CONCATENATED_NODE_TYPE,
    FUNCTION_NODE_TYPE,
    MULTIPLICATION_NODE_TYPE
};

class ComputationalNode {
protected:
    enum NodeType nodeType = NodeType::COMPUTATIONAL_NODE_TYPE;
    Tensor value;
    Tensor backward;
    bool learnable = false;
    bool biased = false;
    bool valueNull = true;
    bool backwardNull = true;
    vector<ComputationalNode*> children;
    vector<ComputationalNode*> parents;
public:
    ComputationalNode(bool learnable, bool isBiased, const Tensor& value);
    ComputationalNode(bool learnable, bool isBiased);
    ComputationalNode();
    virtual ~ComputationalNode() = default;
    void add(ComputationalNode* child);
    [[nodiscard]] ComputationalNode* getChild(int index) const;
    [[nodiscard]] ComputationalNode* getParent(int index) const;
    [[nodiscard]] int childrenSize() const;
    [[nodiscard]] int parentsSize() const;
    [[nodiscard]] bool isBiased() const;
    [[nodiscard]] const Tensor& getValue() const;
    void setValue(const Tensor& _value);
    void updateValue();
    [[nodiscard]] bool isLearnable() const;
    [[nodiscard]] const Tensor& getBackward() const;
    void setBackward(const Tensor& _backward);
    [[nodiscard]] bool isValueNull() const;
    void setValueNull();
    [[nodiscard]] bool isBackwardNull() const;
    void setBackwardNull();
    [[nodiscard]] enum NodeType getNodeType() const;
    [[nodiscard]] virtual string to_string() const;
    static Tensor getBiasedPartial(const Tensor& tensor);
};


#endif //COMPUTATIONALGRAPH_COMPUTATIONALNODE_H
