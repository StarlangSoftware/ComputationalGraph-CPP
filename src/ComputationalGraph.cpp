#include "ComputationalGraph.h"

#include <algorithm>
#include <stdexcept>

#include "Node/ConcatenatedNode.h"
#include "Node/FunctionNode.h"

ComputationalGraph::ComputationalGraph(NeuralNetworkParameter *parameters) {
    this->parameters = parameters;
}

ComputationalGraph::~ComputationalGraph() {
    for (const auto node : nodes) {
        delete node;
    }
    for (const auto functionCombiner : functionCombiners) {
        delete functionCombiner;
    }
    delete parameters;
}

/**
 * Keeps track of the nodes of the graph in order to deallocate them later.
 * @param node The node to be registered.
 */
void ComputationalGraph::registerNode(ComputationalNode *node) {
    this->nodes.emplace(node);
}

/**
 * Randomly shuffles the elements within the provided list of tensors.
 * @param tensors The list of tensors to be shuffled.
 * @param randomEngine The random engine used to generate random indices for shuffling.
 */
void ComputationalGraph::shuffle(vector<Tensor> &tensors, default_random_engine &randomEngine) {
    const int size = static_cast<int>(tensors.size());
    uniform_int_distribution<int> distribution(0, size - 1);
    for (int j = 0; j < size; j++) {
        const int i1 = distribution(randomEngine);
        const int i2 = distribution(randomEngine);
        const Tensor tmp = tensors[i1];
        tensors[i1] = tensors[i2];
        tensors[i2] = tmp;
    }
}

/**
 * Adds an input node to the computational graph.
 * @param node The input computational node to be added.
 */
void ComputationalGraph::addInputNode(ComputationalNode *node) {
    registerNode(node);
    inputNodes.emplace_back(node);
}

/**
 * Retrieves the input node from the computational graph at the specified index.
 * @param index The index of the input node to retrieve.
 * @return The input computational node located at the specified index.
 */
ComputationalNode * ComputationalGraph::getInputNode(const int index) const {
    return inputNodes[index];
}

/**
 * Retrieves the size of the input nodes in the computational graph.
 * @return The number of input nodes present in the computational graph.
 */
int ComputationalGraph::inputNodeCount() const {
    return static_cast<int>(inputNodes.size());
}

/**
 * Adds a node which calculates the given function to the computational graph.
 * @param first The node whose value is the input of the function.
 * @param second The function to be calculated.
 * @param isBiased Indicates whether the new node is biased.
 * @return The newly created node.
 */
ComputationalNode * ComputationalGraph::addEdge(ComputationalNode *first, Function *second, const bool isBiased) {
    auto* newNode = new FunctionNode(isBiased, second);
    registerNode(first);
    registerNode(newNode);
    first->add(newNode);
    return newNode;
}

/**
 * Adds the sub-graph of the given function combiner to the computational graph.
 * @param first The node whose value is the input of the function.
 * @param second The function combiner which creates the sub-graph.
 * @param isBiased Indicates whether the last node of the sub-graph is biased.
 * @return The last node of the created sub-graph.
 */
ComputationalNode * ComputationalGraph::addEdge(ComputationalNode *first, FunctionCombiner *second, const bool isBiased) {
    registerNode(first);
    functionCombiners.emplace_back(second);
    ComputationalNode* newNode = second->addEdge(first, isBiased);
    set<ComputationalNode*> visited;
    deque<ComputationalNode*> queue;
    queue.emplace_back(first);
    visited.emplace(first);
    while (!queue.empty()) {
        ComputationalNode* currentNode = queue.front();
        queue.pop_front();
        registerNode(currentNode);
        for (int i = 0; i < currentNode->childrenSize(); i++) {
            ComputationalNode* child = currentNode->getChild(i);
            if (!visited.contains(child)) {
                visited.emplace(child);
                queue.emplace_back(child);
            }
        }
    }
    return newNode;
}

/**
 * Multiplies the values of the given nodes.
 * @param first The node whose value is the left operand of the multiplication.
 * @param second The node whose value is the right operand of the multiplication.
 * @param isBiased Indicates whether the new node is biased.
 * @return The newly created node.
 */
ComputationalNode * ComputationalGraph::addEdge(ComputationalNode *first, MultiplicationNode *second, const bool isBiased) {
    auto* newNode = new MultiplicationNode(false, isBiased, second->isHadamard(), first);
    registerNode(first);
    registerNode(second);
    registerNode(newNode);
    first->add(newNode);
    second->add(newNode);
    return newNode;
}

/**
 * Multiplies the values of the given nodes.
 * @param first The node whose value is the left operand of the multiplication.
 * @param second The node whose value is the right operand of the multiplication.
 * @param isBiased Indicates whether the new node is biased.
 * @param isHadamard Indicates whether the multiplication is element-wise.
 * @return The newly created node.
 */
ComputationalNode * ComputationalGraph::addEdge(ComputationalNode *first, ComputationalNode *second, const bool isBiased,
    const bool isHadamard) {
    auto* newNode = new MultiplicationNode(false, isBiased, isHadamard, first);
    registerNode(first);
    registerNode(second);
    registerNode(newNode);
    first->add(newNode);
    second->add(newNode);
    return newNode;
}

/**
 * Adds the values of the given nodes.
 * @param first The node whose value is the first operand of the addition.
 * @param second The node whose value is the second operand of the addition.
 * @param isBiased Indicates whether the new node is biased.
 * @return The newly created node.
 */
ComputationalNode * ComputationalGraph::addAdditionEdge(ComputationalNode *first, ComputationalNode *second,
    const bool isBiased) {
    auto* newNode = new ComputationalNode(false, isBiased);
    registerNode(first);
    registerNode(second);
    registerNode(newNode);
    first->add(newNode);
    second->add(newNode);
    return newNode;
}

/**
 * Concatenates the given nodes along the given dimension.
 * @param nodes List of nodes to be concatenated.
 * @param dimension Dimension along which the nodes need to be concatenated.
 * @return A new node that connects to the given nodes.
 */
ComputationalNode * ComputationalGraph::concatEdges(const vector<ComputationalNode *>& nodes, const int dimension) {
    auto* newNode = new ConcatenatedNode(dimension);
    registerNode(newNode);
    for (const auto node : nodes) {
        registerNode(node);
        node->add(newNode);
        newNode->addNode(node);
    }
    return newNode;
}

/**
 * Adds a loss to the computational graph based on the provided output node.
 * Initializes a class label node for use in the loss computation and determines all leaf nodes
 * in the subgraph stemming from the loss node.
 * @param outputNode The output node of the computational graph, for which loss needs to be added.
 * @return The class label node associated with the added loss.
 */
ComputationalNode * ComputationalGraph::addLoss(ComputationalNode *outputNode) {
    auto* classLabelNode = new ComputationalNode();
    registerNode(outputNode);
    registerNode(classLabelNode);
    this->outputNode = outputNode;
    ComputationalNode* lossNode = parameters->getLossFunction()->addLoss(outputNode, classLabelNode, parameters->getBatchDimension());
    this->leafNodes.clear();
    deque<ComputationalNode*> queue;
    set<ComputationalNode*> visited;
    queue.emplace_back(lossNode);
    while (!queue.empty()) {
        ComputationalNode* currentNode = queue.front();
        queue.pop_front();
        registerNode(currentNode);
        if (currentNode->parentsSize() == 0) {
            leafNodes.emplace_back(currentNode);
        }
        for (int i = 0; i < currentNode->parentsSize(); i++) {
            ComputationalNode* parent = currentNode->getParent(i);
            if (!visited.contains(parent)) {
                visited.emplace(parent);
                queue.emplace_back(parent);
            }
        }
    }
    return classLabelNode;
}

/**
 * Recursive helper function to perform depth-first search for topological sorting.
 * @param node The current node being processed.
 * @param visited A set of visited nodes.
 * @return A list representing the partial topological order.
 */
deque<ComputationalNode*> ComputationalGraph::sortRecursive(ComputationalNode *node, set<ComputationalNode *>& visited) {
    deque<ComputationalNode*> queue;
    visited.emplace(node);
    for (int i = 0; i < node->childrenSize(); i++) {
        ComputationalNode* child = node->getChild(i);
        if (!visited.contains(child)) {
            deque<ComputationalNode*> result = sortRecursive(child, visited);
            while (!result.empty()) {
                queue.emplace_back(result.front());
                result.pop_front();
            }
        }
    }
    queue.emplace_back(node);
    return queue;
}

/**
 * Performs topological sorting on the computational graph.
 * @return A list representing the topological order of the nodes.
 */
deque<ComputationalNode *> ComputationalGraph::topologicalSort() {
    deque<ComputationalNode*> sortedList;
    set<ComputationalNode*> visited;
    for (const auto node : leafNodes) {
        if (!visited.contains(node)) {
            deque<ComputationalNode*> queue = sortRecursive(node, visited);
            while (!queue.empty()) {
                sortedList.emplace_back(queue.front());
                queue.pop_front();
            }
        }
    }
    return sortedList;
}

/**
 * Recursive helper function to clear the values and gradients of nodes.
 */
void ComputationalGraph::clearRecursive(set<ComputationalNode *>& visited, ComputationalNode *node) {
    visited.emplace(node);
    if (!node->isLearnable()) {
        node->setValueNull();
    }
    node->setBackwardNull();
    for (int i = 0; i < node->childrenSize(); i++) {
        ComputationalNode* child = node->getChild(i);
        if (!visited.contains(child)) {
            clearRecursive(visited, child);
        }
    }
}

/**
 * Clears the values and gradients of all nodes in the graph.
 */
void ComputationalGraph::clear() {
    set<ComputationalNode*> visited;
    for (const auto node : leafNodes) {
        if (!visited.contains(node)) {
            clearRecursive(visited, node);
        }
    }
}

/**
 * Swaps the last two dimensions of the Tensor.
 * @param length dimension size.
 */
void ComputationalGraph::transposeAxes(const int length, int *axes) {
    for (int i = 0; i < length - 2; i++) {
        axes[i] = i;
    }
    axes[length - 1] = length - 2;
    axes[length - 2] = length - 1;
}

/**
 * Calculates the derivative of the child node with respect to the parent node.
 * @param node Parent node.
 * @param child Child node.
 * @return The gradient tensor.
 */
Tensor ComputationalGraph::calculateDerivative(ComputationalNode *node, ComputationalNode *child) {
    if (child->getNodeType() == FUNCTION_NODE_TYPE) {
        return ((FunctionNode*) child)->derivative();
    }
    Tensor backward;
    if (child->isBiased()) {
        backward = ComputationalNode::getBiasedPartial(child->getBackward());
    } else {
        backward = child->getBackward();
    }
    if (child->getNodeType() == CONCATENATED_NODE_TYPE) {
        auto* _child = (ConcatenatedNode*) child;
        const int dimension = _child->getDimension();
        const int index = _child->getIndex(node);
        int offset = 0;
        for (int p = 0; p < index; p++) {
            offset += child->getParent(p)->getValue().getShape()[dimension];
        }
        const int* shape = node->getValue().getShape();
        const int shapeSize = node->getValue().getShapeSize();
        int inner = 1;
        for (int i = dimension + 1; i < shapeSize; i++) {
            inner *= shape[i];
        }
        const int blockSize = shape[dimension] * inner;
        const int totalSize = backward.getShape()[dimension] * inner;
        const double* childValues = backward.getData();
        const int childSize = backward.getSize();
        auto* newValues = new double[node->getValue().getSize()];
        int target = 0;
        for (int start = offset * inner; start < childSize; start += totalSize) {
            copy_n(childValues + start, blockSize, newValues + target);
            target += blockSize;
        }
        return Tensor(newValues, shape, shapeSize);
    }
    if (child->getNodeType() == MULTIPLICATION_NODE_TYPE) {
        auto* _child = (MultiplicationNode*) child;
        ComputationalNode* left = child->getParent(0);
        ComputationalNode* right = child->getParent(1);
        if (left == node) {
            Tensor rightValue = right->getValue();
            if (_child->isHadamard()) {
                return rightValue.hadamardProduct(backward);
            }
            auto* axes = new int[rightValue.getShapeSize()];
            transposeAxes(rightValue.getShapeSize(), axes);
            Tensor result = backward.multiply(rightValue.transpose(axes));
            delete[] axes;
            return result;
        }
        Tensor leftValue = left->getValue();
        if (_child->isHadamard()) {
            return leftValue.hadamardProduct(backward);
        }
        if (left->isValueNull()) {
            throw invalid_argument("Backward and/or left child values are null.");
        }
        auto* axes = new int[leftValue.getShapeSize()];
        transposeAxes(leftValue.getShapeSize(), axes);
        Tensor result = leftValue.transpose(axes).multiply(backward);
        delete[] axes;
        return result;
    }
    return backward;
}

/**
 * Reduces a gradient to the shape of the node it belongs to. If the node was broadcast in the forward pass,
 * its gradient is larger than its value. In that case, the gradient elements that correspond to the same
 * value element are summed along every dimension where the value has size 1.
 * @param gradient The gradient tensor, possibly with a broadcast (larger) shape.
 * @param v The shape of the node's value. It must have the same number of dimensions as the gradient, and each
 *          dimension must be either 1 or equal to the corresponding dimension of the gradient.
 * @return A gradient tensor with shape v. The given gradient itself is returned if the shapes are already equal.
 */
Tensor ComputationalGraph::sumToShape(Tensor gradient, const int* v) {
    const int* b = gradient.getShape();
    const int shapeSize = gradient.getShapeSize();
    if (equal(b, b + shapeSize, v)) {
        return gradient;
    }
    int size = 1;
    for (int d = 0; d < shapeSize; d++) {
        size *= v[d];
    }
    const double* data = gradient.getData();
    const int dataSize = gradient.getSize();
    auto* values = new double[size]();
    for (int j = 0; j < dataSize; j++) {
        int rest = j, target = 0, stride = 1;
        for (int d = shapeSize - 1; d >= 0; d--) {
            const int position = rest % b[d];
            rest /= b[d];
            if (v[d] != 1) {
                target += position * stride;
                stride *= v[d];
            }
        }
        values[target] += data[j];
    }
    return Tensor(values, v, shapeSize);
}

/**
 * Performs backpropagation on the computational graph.
 */
void ComputationalGraph::backpropagation() {
    deque<ComputationalNode*> sortedNodes = topologicalSort();
    if (sortedNodes.empty()) {
        return;
    }
    ComputationalNode* lossNode = sortedNodes.front();
    sortedNodes.pop_front();
    const Tensor& lossValue = lossNode->getValue();
    auto* backward = new double[lossValue.getSize()];
    for (int i = 0; i < lossValue.getSize(); i++) {
        backward[i] = 1.0;
    }
    lossNode->setBackward(Tensor(backward, lossValue.getShape(), lossValue.getShapeSize()));
    while (!sortedNodes.empty()) {
        ComputationalNode* node = sortedNodes.front();
        sortedNodes.pop_front();
        for (int i = 0; i < node->childrenSize(); i++) {
            ComputationalNode* child = node->getChild(i);
            if (child->parentsSize() == 0) {
                continue;
            }
            Tensor derivative = sumToShape(calculateDerivative(node, child), node->getValue().getShape());
            if (node->isBackwardNull()) {
                node->setBackward(derivative);
            } else {
                node->setBackward(node->getBackward().add(derivative));
            }
        }
    }
    this->parameters->getOptimizer()->updateValues(this->leafNodes);
    clear();
}

/**
 * Add a bias term to the node's value by appending a column of ones.
 * @param tensor The node whose value needs to be biased.
 */
void ComputationalGraph::getBiased(ComputationalNode *tensor) {
    const Tensor& value = tensor->getValue();
    const int shapeSize = value.getShapeSize();
    const int* oldShape = value.getShape();
    const int lastDimensionSize = oldShape[shapeSize - 1];
    const double* oldValues = value.getData();
    const int oldSize = value.getSize();
    const int rowCount = oldSize / lastDimensionSize;
    auto* values = new double[oldSize + rowCount];
    int index = 0;
    for (int i = 0; i < oldSize; i++) {
        values[index++] = oldValues[i];
        if ((i + 1) % lastDimensionSize == 0) {
            values[index++] = 1.0;
        }
    }
    auto* shape = new int[shapeSize];
    for (int i = 0; i < shapeSize; i++) {
        if (i == shapeSize - 1) {
            shape[i] = oldShape[i] + 1;
        } else {
            shape[i] = oldShape[i];
        }
    }
    tensor->setValue(Tensor(values, shape, shapeSize));
    delete[] shape;
}

/**
 * Perform a forward pass and return the predicted values.
 * @return A list of predicted values.
 */
vector<double> ComputationalGraph::predict() {
    vector<double> outputValues = forwardCalculation(false);
    clear();
    return outputValues;
}

/**
 * Perform a forward pass for the training phase.
 * @return A list of predicted values.
 */
vector<double> ComputationalGraph::forwardCalculation() {
    return forwardCalculation(true);
}

/**
 * Perform a forward pass through the computational graph.
 * @param isTraining indicates whether the forward pass is for training or inference.
 * @return A list of predicted values.
 */
vector<double> ComputationalGraph::forwardCalculation(const bool isTraining) {
    deque<ComputationalNode*> sortedNodes = topologicalSort();
    if (sortedNodes.empty()) {
        return {};
    }
    map<ComputationalNode*, vector<ComputationalNode*>> concatenatedNodeMap;
    map<ComputationalNode*, int> counterMap;
    while (sortedNodes.size() > 1) {
        ComputationalNode* currentNode = sortedNodes.back();
        sortedNodes.pop_back();
        if (currentNode->isBiased()) {
            getBiased(currentNode);
        }
        if (currentNode->isValueNull()) {
            throw invalid_argument("leaf node's value must be initialized first.");
        }
        if (currentNode->childrenSize() > 0) {
            if (currentNode == outputNode && !isTraining) {
                break;
            }
            for (int t = 0; t < currentNode->childrenSize(); t++) {
                ComputationalNode* child = currentNode->getChild(t);
                if (child->isValueNull()) {
                    if (child->getNodeType() == FUNCTION_NODE_TYPE) {
                        auto* functionNode = (FunctionNode*) child;
                        Tensor currentValue = currentNode->getValue();
                        if (functionNode->isDropout()) {
                            if (isTraining) {
                                functionNode->calculate(currentValue);
                            } else {
                                functionNode->setValue(currentValue);
                            }
                        } else {
                            functionNode->calculate(currentValue);
                        }
                    } else {
                        if (child->getNodeType() == CONCATENATED_NODE_TYPE) {
                            auto* concatenatedNode = (ConcatenatedNode*) child;
                            if (!concatenatedNodeMap.contains(child)) {
                                concatenatedNodeMap[child] = vector<ComputationalNode*>(child->parentsSize(), nullptr);
                                counterMap[child] = 0;
                            }
                            concatenatedNodeMap[child][concatenatedNode->getIndex(currentNode)] = currentNode;
                            counterMap[child]++;
                            if (child->parentsSize() == counterMap[child]) {
                                child->setValue(concatenatedNodeMap[child][0]->getValue());
                                for (int i = 1; i < concatenatedNodeMap[child].size(); i++) {
                                    child->setValue(child->getValue().concat(concatenatedNodeMap[child][i]->getValue(), concatenatedNode->getDimension()));
                                }
                            }
                        } else {
                            child->setValue(currentNode->getValue());
                        }
                    }
                } else {
                    if (child->getNodeType() == MULTIPLICATION_NODE_TYPE) {
                        Tensor childValue = child->getValue();
                        Tensor currentValue = currentNode->getValue();
                        if (((MultiplicationNode*) child)->isHadamard()) {
                            child->setValue(childValue.hadamardProduct(currentValue));
                        } else {
                            if (((MultiplicationNode*) child)->getPriorityNode() != currentNode) {
                                child->setValue(childValue.multiply(currentValue));
                            } else {
                                child->setValue(currentValue.multiply(childValue));
                            }
                        }
                    } else {
                        Tensor result = child->getValue();
                        Tensor currentValue = currentNode->getValue();
                        child->setValue(result.add(currentValue));
                    }
                }
            }
        }
    }
    return getOutputValue(this->outputNode->getValue());
}
