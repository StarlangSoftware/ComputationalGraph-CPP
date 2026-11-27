//
// Created by Olcay YILDIZ on 26.01.2026.
//

#include "Dropout.h"

#include <cmath>
#include <cstring>

using namespace std;

/**
 * Same hash code as Arrays.hashCode(double[]) of Java.
 * @param values Values to be hashed.
 * @param size Number of values.
 * @return Hash code of the values.
 */
static int32_t hashCode(const double *values, const int size) {
    uint32_t result = 1;
    for (int i = 0; i < size; i++) {
        // Bit pattern of the value, where all NaNs have the same pattern as Double.doubleToLongBits of Java.
        uint64_t bits = 0x7ff8000000000000ULL;
        if (!isnan(values[i])) {
            memcpy(&bits, &values[i], sizeof(bits));
        }
        result = 31 * result + static_cast<uint32_t>(bits ^ (bits >> 32));
    }
    return static_cast<int32_t>(result);
}

Dropout::Dropout(const double p, const long long seed) {
    this->p = p;
    this->seed = seed;
}

/**
 * Finalizer of the SplitMix64 generator.
 * @param z State to be mixed.
 * @return Mixed bits.
 */
uint64_t Dropout::mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/**
 * Computes the dropout values for the given value tensor.
 * @param value The tensor whose values are to be computed.
 * @return Dropout(x) and mask.
 */
FunctionResults Dropout::calculate(const Tensor &value) {
    const double* input = value.getData();
    const int size = value.getSize();
    uint64_t state = 31 * static_cast<uint64_t>(seed) + static_cast<uint64_t>(static_cast<int64_t>(hashCode(input, size)));
    const double multiplier = 1.0 / (1 - p);
    auto* values = new double[size]();
    auto* mask = new double[size]();
    for (int i = 0; i < size; i++) {
        state += 0x9E3779B97F4A7C15ULL;
        const double r = static_cast<double>(mix(state) >> 11) * ldexp(1.0, -53);
        if (r >= p) {
            mask[i] = multiplier;
            values[i] = input[i] * multiplier;
        }
    }
    return {Tensor(values, value.getShape(), value.getShapeSize()), Tensor(mask, value.getShape(), value.getShapeSize())};
}

/**
 * Calculates the derivative of the dropout.
 * @param value mask of the dropout.
 * @param backward Backward tensor.
 * @return Gradient value of the corresponding node.
 */
Tensor Dropout::derivative(const Tensor &value, const Tensor &backward) {
    return backward.hadamardProduct(value);
}
