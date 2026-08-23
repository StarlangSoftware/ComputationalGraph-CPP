//
// Created by Olcay Taner YILDIZ on 23.08.2026.
//

#ifndef COMPUTATIONALGRAPH_FUNCTIONRESULTS_H
#define COMPUTATIONALGRAPH_FUNCTIONRESULTS_H
#include <Tensor.h>

class FunctionResults {
private:
    Tensor output;
    Tensor context;
    bool contextNull;
public:
    FunctionResults(const Tensor& output, const Tensor& context);
    explicit FunctionResults(const Tensor& output);
    [[nodiscard]] const Tensor& getOutput() const;
    [[nodiscard]] const Tensor& getContext() const;
    [[nodiscard]] bool isContextNull() const;
};


#endif //COMPUTATIONALGRAPH_FUNCTIONRESULTS_H
