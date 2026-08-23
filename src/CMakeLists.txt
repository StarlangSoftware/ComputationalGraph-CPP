cmake_minimum_required(VERSION 3.22)
project(ComputationalGraph)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_FLAGS "-O3")

find_package(math REQUIRED)
find_package(classification REQUIRED)

add_library(ComputationalGraph Clipping/ClippingByNorm.cpp
        Clipping/ClippingByNorm.h
        Clipping/ClippingByValue.cpp
        Clipping/ClippingByValue.h
        Clipping/GradientClipping.cpp
        Clipping/GradientClipping.h
        ComputationalGraph.cpp
        ComputationalGraph.h
        Function/AdditionByConstant.cpp
        Function/AdditionByConstant.h
        Function/DELU.cpp
        Function/DELU.h
        Function/DivideByDimensionSize.cpp
        Function/DivideByDimensionSize.h
        Function/Dropout.cpp
        Function/Dropout.h
        Function/ELU.cpp
        Function/ELU.h
        Function/Function.h
        Function/FunctionCombiner.h
        Function/FunctionResults.cpp
        Function/FunctionResults.h
        Function/GELU.cpp
        Function/GELU.h
        Function/Logarithm.cpp
        Function/Logarithm.h
        Function/Mish.cpp
        Function/Mish.h
        Function/MultiplyByConstant.cpp
        Function/MultiplyByConstant.h
        Function/Negation.cpp
        Function/Negation.h
        Function/Power.cpp
        Function/Power.h
        Function/ReLU.cpp
        Function/ReLU.h
        Function/SiLU.cpp
        Function/SiLU.h
        Function/Sigmoid.cpp
        Function/Sigmoid.h
        Function/Softmax.cpp
        Function/Softmax.h
        Function/Softplus.cpp
        Function/Softplus.h
        Function/Tanh.cpp
        Function/Tanh.h
        Function/TanhShrink.cpp
        Function/TanhShrink.h
        Initialization/HeUniformInitialization.cpp
        Initialization/HeUniformInitialization.h
        Initialization/Initialization.h
        Initialization/RandomInitialization.cpp
        Initialization/RandomInitialization.h
        Initialization/UniformXavierInitialization.cpp
        Initialization/UniformXavierInitialization.h
        Loss/CrossEntropyLoss.cpp
        Loss/CrossEntropyLoss.h
        Loss/Loss.h
        Loss/MeanBiasError.cpp
        Loss/MeanBiasError.h
        Loss/MeanSquaredErrorLoss.cpp
        Loss/MeanSquaredErrorLoss.h
        NeuralNetworkParameter.cpp
        NeuralNetworkParameter.h
        Node/ComputationalNode.cpp
        Node/ComputationalNode.h
        Node/ConcatenatedNode.cpp
        Node/ConcatenatedNode.h
        Node/FunctionNode.cpp
        Node/FunctionNode.h
        Node/MultiplicationNode.cpp
        Node/MultiplicationNode.h
        Optimizer/Adam.cpp
        Optimizer/Adam.h
        Optimizer/AdamW.cpp
        Optimizer/AdamW.h
        Optimizer/Optimizer.cpp
        Optimizer/Optimizer.h
        Optimizer/SGDMomentum.cpp
        Optimizer/SGDMomentum.h
        Optimizer/StochasticGradientDescent.cpp
        Optimizer/StochasticGradientDescent.h
        Scheduler/CosineAnnealingLR.cpp
        Scheduler/CosineAnnealingLR.h
        Scheduler/ExponentialLR.cpp
        Scheduler/ExponentialLR.h
        Scheduler/Scheduler.cpp
        Scheduler/Scheduler.h
        Scheduler/SequentialLR.cpp
        Scheduler/SequentialLR.h
        Scheduler/StepLR.cpp
        Scheduler/StepLR.h
)

target_link_libraries(ComputationalGraph math::math classification::classification)
