/*
 * Copyright (c) 2018 Jack Poulson <jack@hodgestar.com>
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#ifndef CATAMARI_SPARSE_LDL_SUPERNODAL_FACTORIZATION_H_
#define CATAMARI_SPARSE_LDL_SUPERNODAL_FACTORIZATION_H_

#include "catamari/blas_matrix.hpp"
#include "catamari/buffer.hpp"
#include "catamari/sparse_ldl/supernodal/checked_sizes.hpp"
#include "catamari/sparse_ldl/supernodal/diagonal_factor.hpp"
#include "catamari/sparse_ldl/supernodal/lower_factor.hpp"
#include "catamari/sparse_ldl/supernodal/supernode_utils.hpp"
#include "catamari/sparse_ldl/supernodal/factorization/SchurComplementStorage.hpp"
#include <tbb/task_group.h>
#include <catamari/sparse_ldl/supernodal/supernode_utils-impl.hpp>

#include "factorization/solve_profile.hpp"
#include <bitset>
#include <stdexcept>

#ifdef CATAMARI_ENABLE_TIMERS
#include "quotient/timer.hpp"
#endif  // ifdef CATAMARI_ENABLE_TIMERS

#include <Eigen/Dense>

#include "catamari_config.hh"

namespace catamari {

// Sparse record for each (source) input matrix entry of its
// destination in factor_values_.
// This is stored in a compressed-sparse-column-type format.
//
// For "block conversion plans", each { dst, src } pair corresponds to an
// `N x N` block stored contiguously at offset `src` in the source matrix data.
// The tricky part is that this block needs to be transposed conditionally
// based on whether it originated from the upper or lower triangle.
// (Blocks originating from the lower triangle or diagonal are transposed;
//  strict upper triangle blocks are not.)
// We therefore use two buckets of entries per column in the block plan:
// the first stores the entries corresponding to transposed blocks (lower tri),
// and the second stores entries for blocks not requiring transposition (strict upper tri).
// The first bucket for column `j` begins at `2 * j` and the second at `2 * j + 1`.
struct ConversionPlan {
    // Destination and source of each input matrix entry appearing in the factor.
    // Crucially does no value initialization, unlike std::pair!
    struct Entry { Int dst, src; };

    void resize(UInt size) { m_entries.Resize(size); }
    bool empty() const { return m_entries.Size() == 0; }
    Int size() const { return m_entries.Size(); }

    const Entry *entries() const { return m_entries.Data(); }
          Entry *entries()       { return m_entries.Data(); }

    // non-block conversion interface
    const Entry *columnData(int j) const { assert(!isBlock); return entries() + columnOffsets[j]; }

    // block conversion interface
    const Entry *columnDataBegin(int j, bool upperTri) const { assert(isBlock); return entries() + columnOffsets[2 * j + upperTri]; }
    const Entry *columnDataEnd  (int j, bool upperTri) const { assert(isBlock); return entries() + columnOffsets[2 * j + upperTri + 1]; }

    Eigen::Array<Int, Eigen::Dynamic, 1> columnOffsets;

    // Overrides to the numerical values to be factored (applied after
    // the standard zeroing/value injection/shifting process and before
    // any elimination updates). This can be used to implement variable pin
    // constraints by overwriting with rows/cols of the identity matrix.
    // Overrides are stored in a *scalar* CSC-type format with index and value
    // records stored jointly in the single `overrides` array.
    struct Override { Int dst; double value; };
    std::vector<Override> overrides;
    Eigen::Array<Int, Eigen::Dynamic, 1> overrideColumnOffsets;
    template<class Field>
    void applyOverrides(Int begin, Int end, Field *factorValues) const {
        if (overrides.empty()) return;
        for (Int k = overrideColumnOffsets[begin]; k < overrideColumnOffsets[end]; ++k)
            factorValues[overrides[k].dst] = Field(overrides[k].value);
    }

    // Numerically guard an analytically positive-semidefinite matrix by
    // replacing each diagonal entry d with (1 + epsilon) d during injection.
    // Conversion-plan overrides are applied afterward.
    double diagonalPerturbationEpsilon = 0.0;

    bool isBlock = false;
private:
    Buffer<Entry> m_entries;
};

template<class Field>
auto eigenMap(BlasMatrixView<Field> &bm) {
    if (bm.leading_dim != bm.height) throw std::runtime_error("map fail!");
    return Eigen::Map<Eigen::Matrix<Field, Eigen::Dynamic, Eigen::Dynamic>>(bm.Data(), bm.height, bm.width);
}

template<class Field>
auto eigenMap(BlasMatrix<Field> &bm) {
    return Eigen::Map<Eigen::Matrix<Field, Eigen::Dynamic, Eigen::Dynamic>>(bm.Data(), bm.Height(), bm.Width());
}

template<class Field>
auto eigenMap(Buffer<Field> &b) {
    return Eigen::Map<Eigen::Matrix<Field, Eigen::Dynamic, 1>>(b.Data(), b.Size());
}

template<class Field>
auto eigenMap(const ConstBlasMatrixView<Field> &bm) {
    if (bm.leading_dim != bm.height) throw std::runtime_error("map fail!");
    return Eigen::Map<const Eigen::Matrix<Field, Eigen::Dynamic, Eigen::Dynamic>>(bm.Data(), bm.height, bm.width);
}
template<class Field>

auto eigenMap(Field *ptr, int size) {
    return Eigen::Map<Eigen::Array<Field, Eigen::Dynamic, 1>>(ptr, size);
}

namespace supernodal_ldl {

// Configuration options for supernodal LDL' factorization.
template <typename Field>
struct Control {
  // Determines the style of the factorization.
  SymmetricFactorizationType factorization_type = kLDLAdjointFactorization;

  // Configuration for the supernodal relaxation.
  SupernodalRelaxationControl relaxation_control;

  // The choice of either left-looking or right-looking LDL' factorization.
  // There is currently no supernodal up-looking support.
  LDLAlgorithm algorithm = kAdaptiveLDL;

  // Whether pivoting within each supernodal diagonal block should be enabled.
  bool supernodal_pivoting = false;

  // The amount of dynamic regularization -- if any -- to use.
  DynamicRegularizationControl<Field> dynamic_regularization;

  // The minimal supernode size to switch to out-of-place trapezoidal solves.
#if defined(__APPLE__)
  Int forward_solve_out_of_place_supernode_threshold = 64;
#else
  Int forward_solve_out_of_place_supernode_threshold = 24;
#endif

  // The minimal supernode size to switch to out-of-place trapezoidal solves.
  // A negative value selects the platform/block-size default.
  Int backward_solve_out_of_place_supernode_threshold = -1;
  Int backward_solve_out_of_place_degree_threshold = -1;

  // // The algorithmic block size for the factorization.
  Int blas_block_size = 64;

  // The size of the matrix tiles for factorization TBB/OpenMP tasks.
  Int factor_tile_size = 256;

  // The size of the matrix tiles for dense outer product TBB/OpenMP tasks.
  Int outer_product_tile_size = 240;

  // The number of columns to group into a single task when multithreading
  // the addition of child Schur complement updates onto the parent.
  Int merge_grain_size = 500;

  // The number of columns to group into a single task when multithreading
  // the scalar structure formation.
  Int sort_grain_size = 200;

  // The minimum ratio of the amount of work in a subtree relative to the
  // nominal amount of flops assigned to each thread (total_work / max_threads)
  // before OpenMP subtasks are launched in the subtree.
  double parallel_ratio_threshold = 0.02;

  // The minimum number of flops in a subtree before OpenMP subtasks are
  // generated.
  double min_parallel_threshold = 1e5;

  bool legacy = false;
  bool record_indefinite_subtrees = false; // Use in combination with WriteSupernodeStats; only suppported with BlockLeftLooking

#ifdef CATAMARI_ENABLE_TIMERS
  // The max number of levels of the supernodal tree to visualize timings of.
  Int max_timing_levels = 4;

  // Whether isolated diagonal entries should have their timings visualized.
  bool avoid_timing_isolated_roots = true;

  // The name of the Graphviz file for the inclusive timing annotations.
  std::string inclusive_timings_filename = "inclusive.gv";

  // The name of the Graphviz file for the exclusive timing annotations.
  std::string exclusive_timings_filename = "exclusive.gv";
#endif  // ifdef CATAMARI_ENABLE_TIMERS
};

#ifdef CATAMARI_ENABLE_TIMERS
struct FactorizationProfile {
  quotient::Timer scalar_elimination_forest;

  quotient::Timer supernodal_elimination_forest;

  quotient::Timer relax_supernodes;

  quotient::Timer initialize_factors;

  quotient::Timer gemm;
  double gemm_gflops = 0;

  quotient::Timer gemm_unpack;

  quotient::Timer herk;
  double herk_gflops = 0;

  quotient::Timer herk_unpack;

  quotient::Timer trsm;
  double trsm_gflops = 0;

  quotient::Timer cholesky;
  double cholesky_gflops = 0;

  quotient::Timer merge;
  quotient::Timer initialize_columns;

  quotient::Timer left_looking;
  quotient::Timer left_looking_allocate;
  quotient::Timer left_looking_update;
  quotient::Timer left_looking_finalize;

  FactorizationProfile()
      : scalar_elimination_forest("scalar_elimination_forest"),
        supernodal_elimination_forest("supernodal_elimination_forest"),
        relax_supernodes("relax_supernodes"),
        initialize_factors("initialize_factors"),
        gemm("gemm"),
        gemm_unpack("gemm_unpack"),
        herk("herk"),
        herk_unpack("herk_unpack"),
        trsm("trsm"),
        cholesky("cholesky"),
        merge("merge"),
        initialize_columns("initialize_columns"),
        left_looking("left_looking"),
        left_looking_allocate("left_looking_allocate"),
        left_looking_update("left_looking_update"),
        left_looking_finalize("left_looking_finalize") {}

  void Reset() {
    scalar_elimination_forest.Reset(scalar_elimination_forest.Name());
    supernodal_elimination_forest.Reset(supernodal_elimination_forest.Name());
    relax_supernodes.Reset(relax_supernodes.Name());
    initialize_factors.Reset(initialize_factors.Name());
    gemm.Reset(gemm.Name());
    gemm_gflops = 0;
    gemm_unpack.Reset(gemm_unpack.Name());
    herk.Reset(herk.Name());
    herk_gflops = 0;
    herk_unpack.Reset(herk_unpack.Name());
    trsm.Reset(trsm.Name());
    trsm_gflops = 0;
    cholesky.Reset(cholesky.Name());
    cholesky_gflops = 0;
    merge.Reset(merge.Name());
    initialize_columns.Reset(initialize_columns.Name());
    left_looking.Reset(left_looking.Name());
    left_looking_allocate.Reset(left_looking_allocate.Name());
    left_looking_update.Reset(left_looking_update.Name());
    left_looking_finalize.Reset(left_looking_finalize.Name());
  }
};

std::ostream& operator<<(std::ostream& os,
                         const FactorizationProfile& profile) {
#if 0
  os << profile.scalar_elimination_forest << "\n"
     << profile.supernodal_elimination_forest << "\n"
     << profile.relax_supernodes << "\n"
     << profile.initialize_factors << "\n"
     << profile.merge << "\n"
     << profile.gemm << " (GFlops: " << profile.gemm_gflops
     << ", GFlop/sec: " << profile.gemm_gflops / profile.gemm.TotalSeconds()
     << ")\n"
     << profile.gemm_unpack << "\n"
     << profile.herk << " (GFlops: " << profile.herk_gflops
     << ", GFlop/sec: " << profile.herk_gflops / profile.herk.TotalSeconds()
     << ")\n"
     << profile.herk_unpack << "\n"
     << profile.trsm << " (GFlops: " << profile.trsm_gflops
     << ", GFlop/sec: " << profile.trsm_gflops / profile.trsm.TotalSeconds()
     << ")\n"
     << profile.cholesky << " (GFlops: " << profile.cholesky_gflops
     << ", GFlop/sec: "
     << profile.cholesky_gflops / profile.cholesky.TotalSeconds() << ")\n";
  if (profile.left_looking.TotalSeconds() > 0.) {
    os << profile.left_looking << "\n"
       << profile.left_looking_allocate << "\n"
       << profile.left_looking_update << "\n"
       << profile.left_looking_finalize << std::endl;
  }
#else
    os << "{ "
       << "\"scalar_elimination_forest\": " << profile.scalar_elimination_forest.TotalSeconds() << ", "
       << "\"supernodal_elimination_forest\": " << profile.supernodal_elimination_forest.TotalSeconds() << ", "
       << "\"relax_supernodes\": " << profile.relax_supernodes.TotalSeconds() << ", "
       << "\"initialize_factors\": " << profile.initialize_factors.TotalSeconds() << ", "
       << "\"merge\": " << profile.merge.TotalSeconds() << ", "
       << "\"gemm\": " << profile.gemm.TotalSeconds() << ", "
       << "\"gemm_unpack\": " << profile.gemm_unpack.TotalSeconds() << ", "
       << "\"herk\": " << profile.herk.TotalSeconds() << ", "
       << "\"herk_unpack\": " << profile.herk_unpack.TotalSeconds() << ", "
       << "\"trsm\": " << profile.trsm.TotalSeconds() << ", "
       << "\"cholesky\": " << profile.cholesky.TotalSeconds() << ", "
       << "\"initialize_columns\": " << profile.initialize_columns.TotalSeconds() << ", "
       << "\"left_looking\": " << profile.left_looking.TotalSeconds() << ", "
       << "\"left_looking_allocate\": " << profile.left_looking_allocate.TotalSeconds() << ", "
       << "\"left_looking_update\": " << profile.left_looking_update.TotalSeconds() << ", "
       << "\"left_looking_finalize\": " << profile.left_looking_finalize.TotalSeconds()
       << " }" << std::endl;
#endif
  return os;
}
#endif  // ifdef CATAMARI_ENABLE_TIMERS

// The user-facing data structure for storing a supernodal LDL' factorization.
template <class Field>
class Factorization {
 public:
#ifdef CATAMARI_ENABLE_TIMERS
  FactorizationProfile profile;
#endif

  using SolveSharedState = RightLookingSharedState<Field, /* ForSolve = */ true>;

  // Profile explicit resets on the calling thread, rather than instrumenting
  // destructors that may run on workers. Release storage; do not retain it.
  static void ResetWithTiming(std::unique_ptr<Factorization>& factorization) {
    if (!factorization) return;
    auto& f = *factorization;
    {
      // BENCHMARK_SCOPED_TIMER_SECTION timer("Solve workspace");
      f.solve_accumulation_groups_.clear();
      f.permute_scratch_.Clear();
      f.solve_shared_state_.schur_complement_storage.Clear();
      f.solve_shared_state_.schur_complement_buffers.Clear();
    }
    {
      // BENCHMARK_SCOPED_TIMER_SECTION timer("Numeric workspace");
      f.shared_state_.cholesky_flowgraphs.clear();
      f.shared_state_.schur_complement_storage.Clear();
      f.shared_state_.schur_complement_buffers.Clear();
    }
    {
      // BENCHMARK_SCOPED_TIMER_SECTION timer("Factor values");
      f.factor_values_.data.Clear();
    }
    {
      // BENCHMARK_SCOPED_TIMER_SECTION timer("Factor structure");
      f.lower_factor_.reset();
      f.diagonal_factor_.reset();
    }
    {
      // BENCHMARK_SCOPED_TIMER_SECTION timer("Remaining metadata");
      factorization.reset();
    }
  }

  // Analyze a value-free pattern without instantiating numerical kernels.
  template <class Matrix>
  void AnalyzePattern(const Matrix& matrix, const SymmetricOrdering& ordering,
                      const Control<Field>& control,
                      scalar_ldl::EliminationForestWorkspace* workspace = nullptr,
                      bool structure_only = false) {
    BENCHMARK_SCOPED_TIMER_SECTION timer("supernodal_ldl.Factorization.Factor");
    if (structure_only && control.legacy)
      throw std::invalid_argument("Structure-only analysis requires non-legacy storage");
    InitializeSymbolic(matrix, ordering, control, workspace, structure_only);
  }

  // Factors the given matrix using the prescribed permutation.
  SparseLDLResult<Field> Factor(const CoordinateMatrix<Field>& matrix,
                                const SymmetricOrdering& manual_ordering,
                                const Control<Field>& control, bool symbolic_only = false,
                                scalar_ldl::EliminationForestWorkspace* workspace = nullptr);

  // Factors the given matrix after having previously factored another matrix
  // with the same sparsity pattern.
  // (Legacy version that reads data from `matrix`!)
  SparseLDLResult<Field> RefactorWithFixedSparsityPattern(
      const CoordinateMatrix<Field>& matrix);

  // Factors the given matrix after having previously factored another matrix
  // with the same sparsity pattern -- the control structure is allowed to
  // change in minor ways.
  // (currently disabled)
  SparseLDLResult<Field> RefactorWithFixedSparsityPattern(
      const CoordinateMatrix<Field>& matrix, const Control<Field>& control);

  SparseLDLResult<Field> RefactorWithFixedSparsityPattern(const ConversionPlan &cplan, Int blockSize, const Field *Ax, Field sigma = 0, const Field *Bx = nullptr) {
      RequireNumericStorage();
      if (blockSize != lower_factor_->IndexBlockSize())
          throw std::runtime_error("Numerical kernel block size must match index block size");
      CoordinateMatrix<Field> dummy;
      m_inputData.cplan = &cplan;
      m_inputData.Ax = Ax;
      m_inputData.Bx = Bx;
      m_inputData.sigma = sigma;
      if (control_.algorithm == kLeftLookingLDL) {
          SparseLDLResult<Field> result;
          if      (blockSize == 3) result = BlockLeftLooking<3>();
          else if (blockSize == 2) result = BlockLeftLooking<2>();
          else                     result = BlockLeftLooking<1>();
          // auto result = LeftLooking(dummy);
#ifdef CATAMARI_ENABLE_TIMERS
          std::cout << profile << std::endl;
#endif  // ifdef CATAMARI_ENABLE_TIMERS
        return result;
      }
      if (blockSize == 3) return BlockRightLooking<3>();
      if (blockSize == 2) return BlockRightLooking<2>();
      return BlockRightLooking<1>();
      // return RightLooking(dummy);
  }

  struct MatrixData {
    const ConversionPlan *cplan = nullptr; // Plan for copying each entry lower_factor_.
    const Field *Ax = nullptr; // Nonzero values of matrix to factor
    Field sigma = 0;           // Hessian modification shift magnitude. This means we factor `A + sigma I` or `A + sigma B` depending on whether `Bx == nullptr`.
    const Field *Bx = nullptr; // Nonzero values of Hessian modification shift
    void injectEntries(const Int j, Field *factorVals, Field &diagEntry) {
      if (Bx) {
        for (const ConversionPlan::Entry *e = cplan->columnData(j); e < cplan->columnData(j + 1); ++e)
            factorVals[e->dst] = Ax[e->src] + sigma * Bx[e->src];
      }
      else {
        for (const ConversionPlan::Entry *e = cplan->columnData(j); e < cplan->columnData(j + 1); ++e)
            factorVals[e->dst] = Ax[e->src];
        diagEntry += sigma;
      }
    }

    // Inject the entries for columns jbegin...jend - 1
    void injectEntries(const Int jbegin, const Int jend, Field *factorVals) {
      const ConversionPlan::Entry *begin = cplan->columnData(jbegin);
      const ConversionPlan::Entry *end   = cplan->columnData(jend);
      if (Bx) {
        for (const ConversionPlan::Entry *e = begin; e < end; ++e)
            factorVals[e->dst] = Ax[e->src] + sigma * Bx[e->src];
      }
      else {
        for (const ConversionPlan::Entry *e = begin; e < end; ++e)
            factorVals[e->dst] = Ax[e->src];
      }
    }

    // Inject the entries for (scalar) columns jbegin...jend - 1
    template<Int BlockSize>
    void injectEntriesBlockCPlan(Int jbegin, Int jend, Field *factorVals, const Int dst_leading_dim) {
        // Fall back to individual scalar injection if we don't actually have a block conversion plan.
        if (!cplan->isBlock) { return injectEntries(jbegin, jend, factorVals); }
        assert((jbegin % BlockSize == 0) && (jend % BlockSize == 0));
        jbegin /= BlockSize;
        jend   /= BlockSize;
        if (Bx) {
            // Proceed one block column at a time.
            for (Int j = jbegin; j < jend; ++j) {
                { // Blocks sourced from the lower triangle (transpose)
                    const ConversionPlan::Entry *begin = cplan->columnDataBegin(j, false);
                    const ConversionPlan::Entry *end   = cplan->columnDataEnd  (j, false);
                    for (const ConversionPlan::Entry *e = begin; e < end; ++e) {
                        Field *dst = factorVals + e->dst;
                        Int src_offset = e->src;
                        for (Int cj = 0; cj < BlockSize; ++cj) {
                            for (Int ci = 0; ci < BlockSize; ++ci)
                                dst[ci] = Ax[src_offset + ci * BlockSize + cj] + sigma * Bx[src_offset + ci * BlockSize + cj];
                            dst += dst_leading_dim;
                        }
                    }
                }
                { // Blocks sourced from the strict upper triangle (no transpose)
                    const ConversionPlan::Entry *begin = cplan->columnDataBegin(j, true);
                    const ConversionPlan::Entry *end   = cplan->columnDataEnd  (j, true);
                    for (const ConversionPlan::Entry *e = begin; e < end; ++e) {
                        Field *dst = factorVals + e->dst;
                        Int src_offset = e->src;
                        for (Int cj = 0; cj < BlockSize; ++cj) {
                            for (Int ci = 0; ci < BlockSize; ++ci)
                                dst[ci] = Ax[src_offset + cj * BlockSize + ci] + sigma * Bx[src_offset + cj * BlockSize + ci];
                            dst += dst_leading_dim;
                        }
                    }
                }
            }
        }
        else {
            // Proceed one block column at a time.
            const Int *columnOffsetPtr = cplan->columnOffsets.data() + 2 * jbegin;
            const ConversionPlan::Entry *base = cplan->entries(), *begin, *end;
            for (Int j = jbegin; j < jend; ++j) {
                // Blocks sourced from the lower triangle (transpose)
                begin = base + *(columnOffsetPtr++);
                end   = base + *(columnOffsetPtr++);
                for (const ConversionPlan::Entry *e = begin; e < end; ++e) {
                    copyBlockContiguousSrcTranspose<BlockSize>(Ax + e->src, factorVals + e->dst, dst_leading_dim);
                    // Field *dst = factorVals + e->dst;
                    // const Int base_src_offset = e->src;
                    // for (Int cj = 0; cj < BlockSize; ++cj) {
                    //     Int src_offset = base_src_offset + cj;
                    //     for (Int ci = 0; ci < BlockSize; ++ci) {
                    //         dst[ci] = Ax[src_offset];
                    //         src_offset += BlockSize;
                    //     }
                    //     dst += dst_leading_dim;
                    // }
                }
                // Blocks sourced from the strict upper triangle (no transpose)
                begin = end;
                end = base + *columnOffsetPtr;
                for (const ConversionPlan::Entry *e = begin; e < end; ++e)
                    copyBlockContiguousSrc<BlockSize>(Ax + e->src, factorVals + e->dst, dst_leading_dim);
            }
        }
    }
  };
  MatrixData m_inputData;

  void ApplyDiagonalPerturbation(Int begin, Int end, BlasMatrixView<Field> &diagonal_block) {
      const double epsilon = m_inputData.cplan->diagonalPerturbationEpsilon;
      if (epsilon == 0.0) return;
      const Field multiplier = Field(1.0 + epsilon);
      for (Int c = begin; c < end; ++c)
          diagonal_block(c, c) *= multiplier;
  }

  // Initialize column `j` of the factor by zero-initializing it and then copying
  // in values of the matrix `A` or `A + sigma B`
  void InitializeFactorColumn(Int j, Int local_j, BlasMatrixView<Field> &diagonal_block) {
      using VMap = Eigen::Map<Eigen::Matrix<Field, Eigen::Dynamic, 1>>;
      // Note: diagonal_block.leading_dim is the full nonzero height due to how blocks are interleaved
      Int numColumnEntries = diagonal_block.leading_dim - local_j; // Number of nonzero entries on the diagonal of L and below
      VMap(diagonal_block.Pointer(local_j, local_j), numColumnEntries).setZero();
      m_inputData.injectEntries(j, factor_values_.Data(), diagonal_block(local_j, local_j));
      ApplyDiagonalPerturbation(local_j, local_j + 1, diagonal_block);
      m_inputData.cplan->applyOverrides(j, j + 1, factor_values_.Data());
  }

  template<Int BlockSize>
  void InitializeFactorBlockColumn(Int j, Int local_j, BlasMatrixView<Field> &diagonal_block) {
      // Zero out this block column
      FillZerosLowerTriangularMiddleCols(diagonal_block.data, local_j, local_j + BlockSize, diagonal_block.leading_dim);

      m_inputData.injectEntries(j, j + BlockSize, factor_values_.Data());
      if (!m_inputData.Bx && m_inputData.sigma != 0) {
          for (Int c = 0; c < BlockSize; ++c)
              diagonal_block(local_j + c, local_j + c) += m_inputData.sigma;
      }
      ApplyDiagonalPerturbation(local_j, local_j + BlockSize, diagonal_block);
      m_inputData.cplan->applyOverrides(j, j + BlockSize, factor_values_.Data());
  }

  void InitializeFactorColumns(Int supernode_offset, Int jstart, Int jend, BlasMatrixView<Field> &diagonal_block) {
      FillZerosLowerTriangularMiddleCols(diagonal_block.data, jstart, jend, diagonal_block.leading_dim);

      m_inputData.injectEntries(supernode_offset + jstart, supernode_offset + jend, factor_values_.Data());
      if (!m_inputData.Bx && m_inputData.sigma != 0) {
          for (Int c = jstart; c < jend; ++c)
              diagonal_block(c, c) += m_inputData.sigma;
      }
      ApplyDiagonalPerturbation(jstart, jend, diagonal_block);
      m_inputData.cplan->applyOverrides(supernode_offset + jstart, supernode_offset + jend, factor_values_.Data());
  }

  void InitializeFactorSupernodeColumns(Int supernode_offset, Int supernode_size, BlasMatrixView<Field> &diagonal_block) {
      FillZerosLowerTriangular(diagonal_block.data, diagonal_block.width, diagonal_block.leading_dim);

      m_inputData.injectEntries(supernode_offset, supernode_offset + supernode_size, factor_values_.Data());
      if (!m_inputData.Bx && m_inputData.sigma != 0) {
          for (Int c = 0; c < supernode_size; ++c)
              diagonal_block(c, c) += m_inputData.sigma;
      }
      ApplyDiagonalPerturbation(0, supernode_size, diagonal_block);
      m_inputData.cplan->applyOverrides(supernode_offset, supernode_offset + supernode_size, factor_values_.Data());
  }

  // Versions using a block conversion plan.
  template<Int BlockSize>
  void BlockCPlanInitializeFactorBlockColumn(Int j, Int local_j, BlasMatrixView<Field> &diagonal_block) {
      // Zero out this block column
      FillZerosLowerTriangularMiddleCols(diagonal_block.data, local_j, local_j + BlockSize, diagonal_block.leading_dim);

      m_inputData.template injectEntriesBlockCPlan<BlockSize>(j, j + BlockSize, factor_values_.Data(), diagonal_block.leading_dim);
      if (!m_inputData.Bx && m_inputData.sigma != 0) {
          for (Int c = 0; c < BlockSize; ++c)
              diagonal_block(local_j + c, local_j + c) += m_inputData.sigma;
      }
      ApplyDiagonalPerturbation(local_j, local_j + BlockSize, diagonal_block);
      m_inputData.cplan->applyOverrides(j, j + BlockSize, factor_values_.Data());
  }

  template<Int BlockSize>
  void BlockCPlanInitializeFactorColumns(Int supernode_offset, Int jstart, Int jend, BlasMatrixView<Field> &diagonal_block) {
      FillZerosLowerTriangularMiddleCols(diagonal_block.data, jstart, jend, diagonal_block.leading_dim);

      m_inputData.template injectEntriesBlockCPlan<BlockSize>(supernode_offset + jstart, supernode_offset + jend, factor_values_.Data(), diagonal_block.leading_dim);
      if (!m_inputData.Bx && m_inputData.sigma != 0) {
          for (Int c = jstart; c < jend; ++c)
              diagonal_block(c, c) += m_inputData.sigma;
      }
      ApplyDiagonalPerturbation(jstart, jend, diagonal_block);
      m_inputData.cplan->applyOverrides(supernode_offset + jstart, supernode_offset + jend, factor_values_.Data());
  }

  template<Int BlockSize>
  void BlockCPlanInitializeFactorSupernodeColumns(Int supernode_offset, Int supernode_size, BlasMatrixView<Field> &diagonal_block) {
      FillZerosLowerTriangular(diagonal_block.data, diagonal_block.width, diagonal_block.leading_dim);

      m_inputData.template injectEntriesBlockCPlan<BlockSize>(supernode_offset, supernode_offset + supernode_size, factor_values_.Data(), diagonal_block.leading_dim);
      if (!m_inputData.Bx && m_inputData.sigma != 0) {
          for (Int c = 0; c < supernode_size; ++c)
              diagonal_block(c, c) += m_inputData.sigma;
      }
      ApplyDiagonalPerturbation(0, supernode_size, diagonal_block);
      m_inputData.cplan->applyOverrides(supernode_offset, supernode_offset + supernode_size, factor_values_.Data());
  }

  // Returns the number of rows in the last factored matrix.
  Int NumRows() const;

  // Solve a set of linear systems using the factorization.
  void Solve(BlasMatrixView<Field>* right_hand_sides, Int block_size, bool already_permuted = false) const;

  // Solves a set of linear systems using the lower-triangular factor.
  template<Int BLOCK_SIZE>
  void LowerTriangularSolve(BlasMatrixView<Field>* right_hand_sides) const;

  template<Int BLOCK_SIZE>
  void OpenMPLowerTriangularSolve(
      BlasMatrixView<Field>* right_hand_sides,
      SolveSharedState* shared_state) const;

  // Solves a set of linear systems using the diagonal factor.
  void DiagonalSolve(BlasMatrixView<Field>* right_hand_sides) const;

  void OpenMPDiagonalSolve(BlasMatrixView<Field>* right_hand_sides) const;

  // Solves a set of linear systems using the transpose (or adjoint) of the
  // lower-triangular factor.
  template<Int BLOCK_SIZE>
  void LowerTransposeTriangularSolve(BlasMatrixView<Field>* right_hand_sides) const;

  template<Int BLOCK_SIZE>
  void OpenMPLowerTransposeTriangularSolve(
      BlasMatrixView<Field>* right_hand_sides,
      SolveSharedState* shared_state) const;

  // Prints the diagonal of the factorization.
  void PrintDiagonalFactor(const std::string& label, std::ostream& os) const;

  // Prints the unit lower-triangular matrix.
  void PrintLowerFactor(const std::string& label, std::ostream& os) const;

  Int GetFactorNNZ() const { return nnz_; }

  // Returns a view of the given supernode's permutation vector.
  // NOTE: This is only valid when control.supernodal_pivoting is true.
  BlasMatrixView<Int> SupernodePermutation(Int supernode);

  // Returns a const view of the given supernode's permutation vector.
  // NOTE: This is only valid when control.supernodal_pivoting is true.
  ConstBlasMatrixView<Int> SupernodePermutation(Int supernode) const;

  // Returns an immutable reference to the permutation mapping the original
  // matrix indices into those used for the factorization.
  const Buffer<Int>& Permutation() const;

  // Returns an immutable reference to the permutation mapping the factorization
  // indices into those of the original matrix.
  const Buffer<Int>& InversePermutation() const;

  // Incorporates the details and work required to process the supernode with
  // the given size and degree into the factorization result.
  static void IncorporateSupernodeIntoLDLResult(Int supernode_size, Int degree,
                                                SparseLDLResult<Field>* result);

  // Adds in the contribution of a subtree into an overall result.
  static void MergeContribution(const SparseLDLResult<Field>& contribution,
                                SparseLDLResult<Field>* result);

  // Initializes a supernodal block column of the factorization using the
  // input matrix.
  // Legacy!
  void InitializeBlockColumn(Int supernode,
                             const CoordinateMatrix<Field>& matrix);
#ifdef CATAMARI_OPENMP
  void OpenMPInitializeBlockColumn(Int supernode,
                                   const CoordinateMatrix<Field>& matrix);
#endif  // ifdef CATAMARI_OPENMP

  std::unique_ptr<Factorization> Clone() const {
    std::unique_ptr<Factorization> result = std::make_unique<Factorization>();

    result->control_                            = control_;
    result->ordering_                           = ordering_;
    result->supernode_member_to_index_          = supernode_member_to_index_;
    result->factor_storage_size_                = factor_storage_size_;
    result->max_degree_                         = max_degree_;
    result->max_lower_block_size_               = max_lower_block_size_;
    result->left_looking_workspace_size_        = left_looking_workspace_size_;
    result->left_looking_scaled_transpose_size_ = left_looking_scaled_transpose_size_;
    result->work_estimates_                     = work_estimates_;
    result->total_work_                         = total_work_;

    result->   lower_factor_ = std::make_unique<   LowerFactor<Field>>(*   lower_factor_);
    result->diagonal_factor_ = std::make_unique<DiagonalFactor<Field>>(*diagonal_factor_);
    result->factor_values_   = factor_values_;

    // Point the lower/diagonal factors at the correct data.
    // (Assumes non-legacy interleaved storage.)
    Field *new_base = result->factor_values_.Data();
    const Field *old_base = factor_values_.Data();
    const Int ns = ordering_.supernode_sizes.Size();
    for (Int s = 0; s < ns; ++s) {
        result->   lower_factor_->blocks[s].data = new_base + (   lower_factor_->blocks[s].data - old_base);
        result->diagonal_factor_->blocks[s].data = new_base + (diagonal_factor_->blocks[s].data - old_base);
    }

    return result;
  }

  // Dense storage scales by block_size squared. The scalar row count bounds
  // the expanded permutation entries, supernode offsets and row indices.
  void CheckScalarExpansionSize(Int block_size) const {
      if (block_size < 1 || !lower_factor_ || lower_factor_->IndexBlockSize() != 1)
          throw std::invalid_argument("Expected unscaled symbolic block structure");

      CheckedSizeProduct(NumRows(), block_size, "scalar dimension");
      const Int block_area = CheckedSizeProduct(block_size, block_size, "block area");
      CheckedSizeProduct(factor_storage_size_, block_area, "factor storage");
      CheckedSizeProduct(max_lower_block_size_, block_area, "lower block workspace");
      if (control_.algorithm == kLeftLookingLDL) {
          CheckedSizeProduct(left_looking_workspace_size_, block_area, "left-looking workspace");
          CheckedSizeProduct(left_looking_scaled_transpose_size_, block_area, "scaled transpose workspace");
      }
      else {
          const Int degree = CheckedSizeProduct(max_degree_, block_size, "supernode degree");
          CheckedSizeProduct(degree, degree, "Schur complement storage");
      }
  }

  std::unique_ptr<Factorization> ExpandSymbolicFactorizationToScalar(Int block_size, Buffer<Field>* factor_values = nullptr) const {
      BENCHMARK_SCOPED_TIMER_SECTION timer("ExpandSymbolicFactorizationToScalar");
      CheckScalarExpansionSize(block_size);
      const Int block_area = block_size * block_size;

      std::unique_ptr<Factorization> result = std::make_unique<Factorization>();
      result->control_  = control_;
      result->ordering_ = ordering_;

      // Child maps depend on scalar offsets and must be built for the new layout.
      result->ordering_.assembly_forest.num_child_diag_indices.Clear();
      result->ordering_.assembly_forest.child_rel_indices_offsets.Clear();
      result->ordering_.assembly_forest.child_rel_indices.Clear();

      // "Upgrade" the supernode sizes to be multiples of the block size.
      using VMap = Eigen::Map<Eigen::Matrix<Int, Eigen::Dynamic, 1>>;
      VMap(result->ordering_.supernode_sizes  .Data(), result->ordering_.supernode_sizes  .Size()) *= block_size;
      VMap(result->ordering_.supernode_offsets.Data(), result->ordering_.supernode_offsets.Size()) *= block_size;

      // Upgrade the ordering permutation
      {
          // BENCHMARK_SCOPED_TIMER_SECTION timer2("UpgradePermutation");
          auto upgrade_permutation = [block_size](Buffer<Int> &perm) {
              Int m = perm.Size();
              std::decay_t<decltype(perm)> scalarPermutation(block_size * m);
              for (Int i = 0; i < m; ++i) {
                  for (Int j = 0; j < block_size; ++j)
                      scalarPermutation[block_size * i + j] = perm[i] * block_size + j;
              }
              perm = std::move(scalarPermutation);
          };

          upgrade_permutation(result->ordering_.permutation);
          upgrade_permutation(result->ordering_.inverse_permutation);
      }

      {
          // BENCHMARK_SCOPED_TIMER_SECTION timer2("Expand supernode_member_to_index");
          Buffer<Int> upgraded_supernode_member_to_index(supernode_member_to_index_.Size() * block_size);
          for (Int i = 0; i < supernode_member_to_index_.Size(); ++i) {
              const Int supernode = supernode_member_to_index_[i];
              for (Int j = 0; j < block_size; ++j)
                  upgraded_supernode_member_to_index[i * block_size + j] = supernode;
          }
          result->supernode_member_to_index_ = std::move(upgraded_supernode_member_to_index);
      }

      result->max_degree_ = max_degree_ * block_size;
      result->max_lower_block_size_ = max_lower_block_size_ * block_area;

      const Int num_supernodes = ordering_.supernode_sizes.Size();
      {
          // BENCHMARK_SCOPED_TIMER_SECTION timer2("Allocate Factors");
          Buffer<Int> supernode_degrees(num_supernodes);
          for (Int s = 0; s < num_supernodes; ++s)
              supernode_degrees[s] = block_size * lower_factor_->blocks[s].height;

          // Move only the owning buffer. m_allocateFactors refreshes the fresh
          // BlasMatrix view and all block views, growing storage only if needed.
          if (factor_values) result->factor_values_.data = std::move(*factor_values);
          result->m_allocateFactors(supernode_degrees, block_size);
      }

      {
          // BENCHMARK_SCOPED_TIMER_SECTION timer2("Expand Lower Factor");
          const auto &block_lf = *lower_factor_;
          const auto &block_df = *diagonal_factor_;
          auto      &scalar_lf = *result->lower_factor_;
          auto      &scalar_df = *result->diagonal_factor_;

          if (block_lf.HasValues() || block_df.HasValues())
              throw std::runtime_error("Legacy mode does not support block factorization!");

          // Retain one index per original block, scaled to a scalar base offset.
          parallel_for_range(num_supernodes, [&](Int s) {
              Int num_block_structure_indices = std::distance( block_lf.StructureBeg(s),  block_lf.StructureEnd(s));
              Int num_structure_indices       = std::distance(scalar_lf.StructureBeg(s), scalar_lf.StructureEnd(s));
              if (num_block_structure_indices != num_structure_indices) { throw std::logic_error("Structure size mismatch"); }

              Int *dst = scalar_lf.StructureBeg(s);
              for (const Int *src = block_lf.StructureBeg(s); src != block_lf.StructureEnd(s); ++src)
                  *dst++ = block_size * *src;
          }, /* grain_size */ 64, /* parallelism_threshold */ 128);

          // Left-looking-specific structures and workspace sizes
          if (control_.algorithm == kLeftLookingLDL) {
              result->left_looking_workspace_size_        = left_looking_workspace_size_ * block_area;
              result->left_looking_scaled_transpose_size_ = left_looking_scaled_transpose_size_ * block_area;

              // Note: we could upgrade this rather than recomputing it if
              // we add appropriate accessor methods to `LowerFactor`.
              scalar_lf.FillIntersectionSizes(result->ordering_.supernode_sizes,
                                              result->supernode_member_to_index_);
          }
      }

      return result;
  }

  double EstimateTotalWork() const {
      const Int num_supernodes = ordering_.supernode_sizes.Size();
      double flop_estimate = 0;
      for (Int supernode = 0; supernode < num_supernodes; ++supernode) {
          const ConstBlasMatrixView<Field> &lower_block = lower_factor_->blocks[supernode].ToConst();
          const double s = lower_block.width;  // supernode size
          const double d = lower_block.height; // degree
          flop_estimate += s * s * s / 3.; // Factor diagonal block: s^3 / 3
          flop_estimate += s * s * d;      // Solve against diagonal block: s^2 d
          flop_estimate += d * d * s;      // Schur complement update outer products: d^2 s
      }

      return flop_estimate;
  }

  void WriteFinegrainedTimerStats(const std::string &directory, Int max_levels = std::numeric_limits<Int>::max()) const {
      shared_state_.WriteFinegrainedTimerStats(directory, ordering_.assembly_forest, max_levels);
  }

  void ConfigureSolveProfile(bool enabled, int max_depth = -1, Int min_width = 0) {
      solve_profile_.configure(ordering_, enabled, max_depth, min_width);
  }
  void ResetSolveProfile() { solve_profile_.reset(); }
  void WriteSolveProfile(const std::string &path) const { solve_profile_.write(path); }

  void WriteFinegrainedSolveTimerStats(const std::string &directory, Int max_levels = std::numeric_limits<Int>::max()) const {
      solve_shared_state_.WriteFinegrainedTimerStats(directory, ordering_.assembly_forest, max_levels);
  }

  void ResetFinegrainedSolveTimerStats() {
#if CATAMARI_FINEGRAINED_TIMERS
      solve_shared_state_.finegrained_timers.clear();
#endif
  }

  // Only can be called after `InitialFactorizationSetup` because it needs access to
  // the supernode degrees via an allocated `lower_factor_`.
  void WriteSupernodeStats(const std::string &path, Int max_levels = std::numeric_limits<Int>::max()) const {
      if (factor_values_.Height() == 0) throw std::runtime_error("Factorization not initialized");
      const bool has_work_estimates = work_estimates_.Size() == ordering_.supernode_sizes.Size();
      const bool has_indefiniteness_stats = supernode_indefiniteness_stats_.Size() == ordering_.supernode_sizes.Size();

      // Faster-to-parse format
      WriteForestWithNodeLabels(path,
              [this, has_work_estimates, has_indefiniteness_stats](Int supernode) {
                  std::stringstream ss;
                  ss << "{ " << "\"size\": " << ordering_.supernode_sizes[supernode]
                             << ", \"deg\": " << lower_factor_->blocks[supernode].Height();
#if CATAMARI_FINEGRAINED_TIMERS
                  ss << ", \"thread\": " << shared_state_.finegrained_timers.assigned_thread[supernode];
#endif
                  if (has_work_estimates) {
                    ss << ", \"work\": " << work_estimates_[supernode];
                    ss << ", \"parallel_mask\": [";
                    for (Int nt = 2; nt < 32; nt *= 2) {
                        double min_parallel_ratio_work = (total_work_ * control_.parallel_ratio_threshold) / nt;
                        double min_parallel_work = std::max(control_.min_parallel_threshold, min_parallel_ratio_work);
                        if (nt > 2) ss << ", ";
                        ss << (work_estimates_[supernode] > min_parallel_work);
                    }
                    ss << "]";
                  }
                  if (has_indefiniteness_stats) {
                    ss << ", \"indefinite\": " << supernode_indefiniteness_stats_[supernode];
                  }
                  ss << " }";

                  return ss.str();
              },
              ordering_.assembly_forest);
  }

  Buffer<int> supernode_indefiniteness_stats_; // recorded only by BlockLeftLooking when `control_.record_indefinite_subtrees == true`

 private:
  // The control structure for the factorization.
  Control<Field> control_;

  // The representation of the permutation matrix P so that P A P' should be
  // factored. Typically, this permutation is the composition of a
  // fill-reducing ordering and a supernodal relaxation permutation.
public:
  SymmetricOrdering ordering_;

  // An array of length 'num_rows'; the i'th member is the index of the
  // supernode containing column 'i'.
  Buffer<Int> supernode_member_to_index_;
private:

  // Padded diagonal and lower entries, including for a structure-only factor.
  Int factor_storage_size_ = 0;

  // The largest degree of a supernode in the factorization.
  Int max_degree_ = 0;

  // The largest number of entries in any supernode's lower block.
  Int max_lower_block_size_ = 0;

  // The maximum workspace needed for a diagonal or subdiagonal update of a
  // block column of a supernode.
  Int left_looking_workspace_size_ = 0;

  // The maximum workspace needed for storing the scaled transpose of an
  // intersection of a block column with an ancestor supernode.
  // This is only nonzero for LDL^T and LDL^H factorizations.
  Int left_looking_scaled_transpose_size_ = 0;

public:
  // The subdiagonal-block portion of the lower-triangular factor.
  std::unique_ptr<LowerFactor<Field>> lower_factor_;

  // The block-diagonal factor.
  std::unique_ptr<DiagonalFactor<Field>> diagonal_factor_;

  // Number of stored scalar nonzeros in L.
  // This is less than the values actually stored since the diagonal blocks are
  // not stored in a packed format.
  Int nnz_ = 0;

  BlasMatrix<Field> factor_values_;
private:

  // If supernodal_pivoting is enabled, all of the supernode permutation
  // vectors are stored within this single buffer.
  BlasMatrix<Int> supernode_permutations_;

  // Julian Panetta: cache work estimates
  Buffer<double> work_estimates_;
  double total_work_;

  // Julian Panetta: cache right-looking factorization shared state
  RightLookingSharedState<Field> shared_state_;

  mutable Buffer<Field> permute_scratch_;
  mutable SolveSharedState solve_shared_state_;
  mutable SolveProfile solve_profile_;
  // Cached contiguous postorder intervals for serial subtrees.
  mutable Buffer<Int> solve_postorder_, solve_subtree_begin_, solve_subtree_end_;
  struct SolveAccumulationGroup {
    Int root;
    std::vector<Field> scratch;
  };
  mutable bool solve_accumulation_ready_ = false;
  mutable std::vector<SolveAccumulationGroup> solve_accumulation_groups_;
  mutable Buffer<Int> solve_accumulation_group_for_root_, solve_accumulation_owned_, solve_accumulation_offsets_;
  mutable std::vector<Int> solve_accumulation_external_;
  void PrepareSolveAccumulationCache() const;
  template<Int BLOCK_SIZE>
  void SolveAccumulationGroupForward(Int group, BlasMatrixView<Field>* rhs,
                                     SolveSharedState* shared_state) const;
  // Performs the initial analysis (and factorization initialization) for a
  // particular sparsity pattern. Subsequent factorizations with the same
  // sparsity pattern can reuse the symbolic analysis.
  // When `block_size != 1`, each nonzero in `matrix` represents a
  // `block_size x block_size` nonzero block.
  template <class Matrix>
  void InitializeSymbolic(const Matrix& matrix, const SymmetricOrdering& ordering,
                          const Control<Field>& control,
                          scalar_ldl::EliminationForestWorkspace* workspace,
                          bool structure_only = false);

  template <class Matrix>
  void InitialFactorizationSetup(const Matrix& matrix,
                                scalar_ldl::EliminationForestWorkspace* workspace = nullptr);
#ifdef CATAMARI_OPENMP
  void OpenMPInitialFactorizationSetup(const CoordinateMatrix<Field>& matrix);
#endif  // ifdef CATAMARI_OPENMP

  // TODO(Jack Poulson): Add ReinitializeFactorization.

  // Form the (possibly relaxed) supernodes for the factorization.
  template <class Matrix>
  void FormSupernodes(const Matrix& matrix,
                      Buffer<Int>* supernode_degrees,
                      scalar_ldl::EliminationForestWorkspace* workspace = nullptr);

#ifdef CATAMARI_OPENMP
  void OpenMPFormSupernodes(const CoordinateMatrix<Field>& matrix,
                            Buffer<Int>* supernode_degrees);
#endif  // ifdef CATAMARI_OPENMP

private:
  bool structure_only_ = false;
  void RequireNumericStorage() const {
    if (structure_only_)
      throw std::logic_error("Expand a structure-only factor before numerical use");
  }

  template <class Matrix>
  void InitializeFactors(const Matrix& matrix,
                         const Buffer<Int>& supernode_degrees);
#ifdef CATAMARI_OPENMP
  void OpenMPInitializeFactors(const CoordinateMatrix<Field>& matrix,
                               const Buffer<Int>& supernode_degrees);
#endif  // ifdef CATAMARI_OPENMP


  template<Int BlockSize>
  SparseLDLResult<Field> BlockLeftLooking(); // matrix data is accessed via the ConversionPlan!
  SparseLDLResult<Field> LeftLooking(const CoordinateMatrix<Field>& matrix);

  template<Int BlockSize>
  SparseLDLResult<Field> BlockRightLooking(); // matrix data is accessed via the ConversionPlan!

  template<Int BlockSize>
  bool BlockRightLookingSubtree(
      Int supernode,
      const DynamicRegularizationParams<Field>& dynamic_reg_params,
      const Buffer<double>& work_estimates, double min_parallel_work,
      RightLookingSharedState<Field>* shared_state,
      SparseLDLResult<Field>* result,
      SchurComplementStorage<Field> *subtreeStorage = nullptr);

  template<Int BlockSize>
  void BlockLeftLookingSupernodeUpdate(Int main_supernode,
                                       LeftLookingSharedState* shared_state,
                                       PrivateState<Field>* private_state);

  void LeftLookingSupernodeUpdate(Int main_supernode,
                                  LeftLookingSharedState* shared_state,
                                  PrivateState<Field>* private_state);

  template<Int BlockSize>
  bool BlockRightLookingSupernodeFinalize(
      Int supernode,
      const DynamicRegularizationParams<Field>& dynamic_reg_params,
      RightLookingSharedState<Field>* shared_state,
      SparseLDLResult<Field>* result);
  bool LeftLookingSupernodeFinalize(
      Int main_supernode,
      const DynamicRegularizationParams<Field>& dynamic_reg_params,
      SparseLDLResult<Field>* result);

  //////////////////////////////////////////////////////////////////////////////
  // Legacy versions (for performance comparisons)
  //////////////////////////////////////////////////////////////////////////////
  SparseLDLResult<Field> RightLooking(const CoordinateMatrix<Field>& matrix);
  SparseLDLResult<Field> OpenMPRightLookingLegacy( const CoordinateMatrix<Field>& matrix);
  bool RightLookingSubtree( // Legacy
      Int supernode, const CoordinateMatrix<Field>& matrix,
      const DynamicRegularizationParams<Field>& dynamic_reg_params,
      RightLookingSharedState<Field>* shared_state,
      PrivateState<Field>* private_state, SparseLDLResult<Field>* result);
  bool OpenMPRightLookingLegacySubtree( // Legacy
      Int supernode, const CoordinateMatrix<Field>& matrix,
      const DynamicRegularizationParams<Field>& dynamic_reg_params,
      const Buffer<double>& work_estimates, double min_parallel_work,
      RightLookingSharedState<Field>* shared_state,
      Buffer<PrivateState<Field>>* private_states,
      SparseLDLResult<Field>* result);
  bool RightLookingSupernodeFinalize(
      Int supernode,
      const DynamicRegularizationParams<Field>& dynamic_reg_params,
      RightLookingSharedState<Field>* shared_state,
      PrivateState<Field>* private_state, SparseLDLResult<Field>* result);
  bool OpenMPRightLookingLegacySupernodeFinalize(
      Int supernode,
      const DynamicRegularizationParams<Field>& dynamic_reg_params,
      RightLookingSharedState<Field>* shared_state,
      Buffer<PrivateState<Field>>* private_state,
      SparseLDLResult<Field>* result);

  // Performs the portion of the lower-triangular solve corresponding to the
  // subtree with the given root supernode.
  template<Int BLOCK_SIZE>
  void LowerTriangularSolveRecursion(Int supernode,
                                     BlasMatrixView<Field>* right_hand_sides,
                                     Buffer<Field>* workspace) const;
  template<Int BLOCK_SIZE>
  void OpenMPLowerTriangularSolveRecursion(
      Int supernode, BlasMatrixView<Field>* right_hand_sides,
      SolveSharedState* shared_state, int level) const;

#define MAX_THREADS 32
  // An alternative strategy for parallelizing the forward substition:
  // have each thread maintain its own copy of the RHS vector to collect
  // contributions from earlier columns.
  template<Int BLOCK_SIZE>
  void ParallelLowerTriangularSolveThreadLocalRHSRecursion(
		Int supernode, BlasMatrixView<Field>* right_hand_sides,
		Buffer<Buffer<Field>> *thread_workspaces,
        std::bitset<MAX_THREADS> &contributingThreads, int level) const;

  // Performs the trapezoidal solve associated with a particular supernode.
  template<Int BLOCK_SIZE>
  void LowerSupernodalTrapezoidalSolve(Int supernode,
                                       BlasMatrixView<Field>* right_hand_sides,
                                       Buffer<Field>* workspace) const;

  template<Int BLOCK_SIZE>
  void OpenMPLowerSupernodalTrapezoidalSolve(
      Int supernode, BlasMatrixView<Field>* right_hand_sides,
      BlasMatrixView<Field> *supernode_schur_complement, bool initialize_output = false) const;

  // Performs the portion of the transposed lower-triangular solve
  // corresponding to the subtree with the given root supernode.
  void LowerTransposeTriangularSolveRecursion(
      Int supernode, BlasMatrixView<Field>* right_hand_sides,
      Buffer<Field>* packed_input_buf) const;

  template<Int BLOCK_SIZE>
  void OpenMPLowerTransposeTriangularSolveRecursion(
      Int supernode, BlasMatrixView<Field>* right_hand_sides,
      SolveSharedState* shared_state, int level, tbb::task_group &tg) const;
  mutable std::vector<Buffer<Field>> thread_local_solve_data;

  // Performs the trapezoidal solve associated with a particular supernode.
  template<Int BLOCK_SIZE>
  void LowerTransposeSupernodalTrapezoidalSolve(
      Int supernode, BlasMatrixView<Field>* right_hand_sides,
      Buffer<Field>* workspace) const;

  template<Int BLOCK_SIZE>
  void LowerTransposeSupernodalTrapezoidalSolve(
      Int supernode, BlasMatrixView<Field>* right_hand_sides,
      BlasMatrixView<Field> &work_right_hand_sides) const;

  void m_allocateFactors(const Buffer<Int> &supernode_degrees, Int index_block_size = 1);
};

}  // namespace supernodal_ldl
}  // namespace catamari

#include "catamari/sparse_ldl/supernodal/factorization/common-impl.hpp"
#include "catamari/sparse_ldl/supernodal/factorization/common_openmp-impl.hpp"
#include "catamari/sparse_ldl/supernodal/factorization/io-impl.hpp"
#include "catamari/sparse_ldl/supernodal/factorization/left_looking-impl.hpp"
#include "catamari/sparse_ldl/supernodal/factorization/block_left_looking-impl.hpp"
#include "catamari/sparse_ldl/supernodal/factorization/block_right_looking-impl.hpp"
#include "catamari/sparse_ldl/supernodal/factorization/right_looking_legacy_openmp-impl.hpp"
#include "catamari/sparse_ldl/supernodal/factorization/right_looking-impl.hpp"
#include "catamari/sparse_ldl/supernodal/factorization/solve-impl.hpp"
#include "catamari/sparse_ldl/supernodal/factorization/solve_openmp-impl.hpp"

#endif  // ifndef CATAMARI_SPARSE_LDL_SUPERNODAL_FACTORIZATION_H_
