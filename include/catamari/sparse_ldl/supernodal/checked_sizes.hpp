#ifndef CATAMARI_SUPERNODAL_CHECKED_SIZES_HPP
#define CATAMARI_SUPERNODAL_CHECKED_SIZES_HPP

#include "catamari/buffer.hpp"
#include "catamari/integers.hpp"
#include <limits>
#include <stdexcept>
#include <string>

namespace catamari { namespace supernodal_ldl {

// Factor offsets and dense-kernel dimensions use Int even when allocations
// use size_t. Check before doing arithmetic, including for block expansion.
inline Int CheckedSizeSum(Int a, Int b, const char *what) {
    if (a < 0 || b < 0 || a > std::numeric_limits<Int>::max() - b)
        throw std::overflow_error(std::string("Catamari analysis: ") + what +
            " exceeds the " + std::to_string(8 * sizeof(Int)) + "-bit index limit");
    return a + b;
}
inline Int CheckedSizeProduct(Int a, Int b, const char *what) {
    if (a < 0 || b < 0 || (b && a > std::numeric_limits<Int>::max() / b))
        throw std::overflow_error(std::string("Catamari analysis: ") + what +
            " exceeds the " + std::to_string(8 * sizeof(Int)) + "-bit index limit");
    return a * b;
}

struct FactorStorageSizes {
    Int diagonal = 0, lower = 0, nonzeros = 0;
    Int total() const { return CheckedSizeSum(diagonal, lower, "factor storage"); }
};

// Run before allocating values or forming any block pointers. `scale` permits
// preflighting the scalar layout before expanding a symbolic block factor.
inline FactorStorageSizes CheckedFactorStorageSizes(const Buffer<Int> &sizes,
        const Buffer<Int> &degrees, Int scale = 1, bool needs_schur = true) {
    FactorStorageSizes result;
    for (UInt s = 0; s < sizes.Size(); ++s) {
        const Int w = CheckedSizeProduct(sizes[s], scale, "supernode width");
        const Int h = CheckedSizeProduct(degrees[s], scale, "supernode degree");
        CheckedSizeSum(w, h, "frontal leading dimension");
        if (needs_schur) CheckedSizeProduct(h, h, "Schur complement storage");
        const Int diagonal = CheckedSizeProduct(w, w, "diagonal block storage");
        const Int lower = CheckedSizeProduct(w, h, "lower block storage");
        result.diagonal = CheckedSizeSum(result.diagonal, diagonal, "diagonal factor storage");
        result.lower = CheckedSizeSum(result.lower, lower, "lower factor storage");
        result.total();
        // w*w fits, but w*(w+1) need not: divide before multiplying.
        const Int triangular = (w % 2) ? w * ((w + 1) / 2) : (w / 2) * (w + 1);
        result.nonzeros = CheckedSizeSum(result.nonzeros,
            CheckedSizeSum(triangular, lower, "supernode nonzeros"), "factor nonzeros");
    }
    return result;
}

} } // namespace catamari::supernodal_ldl
#endif
