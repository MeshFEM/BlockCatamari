/*
 * Copyright (c) 2018 Jack Poulson <jack@hodgestar.com>
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#ifndef CATAMARI_SPARSE_LDL_SUPERNODAL_FACTORIZATION_COMMON_IMPL_H_
#define CATAMARI_SPARSE_LDL_SUPERNODAL_FACTORIZATION_COMMON_IMPL_H_

#include <algorithm>
#include <limits>

#include "catamari/dense_basic_linear_algebra.hpp"
#include "catamari/dense_factorizations.hpp"
#include <MeshFEMCore/GlobalBenchmark.hh>

#include "catamari/sparse_ldl/supernodal/factorization.hpp"

namespace catamari {
namespace supernodal_ldl {

template <class Field>
void Factorization<Field>::IncorporateSupernodeIntoLDLResult(
    Int supernode_size, Int degree, SparseLDLResult<Field>* result) {
  // Finish updating the result structure.
  result->largest_supernode =
      std::max(result->largest_supernode, supernode_size);
  result->num_factorization_entries +=
      (supernode_size * (supernode_size + 1)) / 2 + supernode_size * degree;

  // Compute the number of flops for factoring the diagonal block.
  const double diagonal_flops = (IsComplex<Field>::value ? 4. : 1.) *
                                    std::pow(1. * supernode_size, 3.) / 3. +
                                std::pow(1. * supernode_size, 2.) / 2.;

  // Compute the number of flops to update the subdiagonal block.
  const double solve_flops = (IsComplex<Field>::value ? 4. : 1.) * degree *
                             std::pow(1. * supernode_size, 2.);

  // Compute the number of flops for forming the Schur complement.
  const double schur_complement_flops = (IsComplex<Field>::value ? 4. : 1.) *
                                        supernode_size *
                                        std::pow(1. * degree, 2.);

  result->num_diagonal_flops += diagonal_flops;
  result->num_subdiag_solve_flops += solve_flops;
  result->num_schur_complement_flops += schur_complement_flops;
  result->num_factorization_flops +=
      diagonal_flops + solve_flops + schur_complement_flops;
}

template <class Field>
void Factorization<Field>::MergeContribution(
    const SparseLDLResult<Field>& contribution,
    SparseLDLResult<Field>* result) {
  result->num_successful_pivots += contribution.num_successful_pivots;
  result->largest_supernode =
      std::max(result->largest_supernode, contribution.largest_supernode);
  result->num_factorization_entries += contribution.num_factorization_entries;

  result->num_diagonal_flops += contribution.num_diagonal_flops;
  result->num_subdiag_solve_flops += contribution.num_subdiag_solve_flops;
  result->num_schur_complement_flops += contribution.num_schur_complement_flops;
  result->num_factorization_flops += contribution.num_factorization_flops;
}

template <class Field>
template <class Matrix>
void Factorization<Field>::FormSupernodes(
    const Matrix& matrix, Buffer<Int>* supernode_degrees,
    scalar_ldl::EliminationForestWorkspace* workspace) {
  const int max_threads = get_max_num_tbb_threads();

  BENCHMARK_SCOPED_TIMER_SECTION timer("FormSupernodes");
  CATAMARI_START_TIMER(profile.scalar_elimination_forest);
  scalar_ldl::EliminationForestWorkspace local_workspace;
  auto& work = workspace ? *workspace : local_workspace;
  auto& scalar_parents = work.parents;
  auto& scalar_degrees = work.degrees;
  constexpr bool explicitly_permute = false;  // TODO(Jack Poulson): Make optional.
  if (ordering_.permutation.Empty()) {
    scalar_ldl::EliminationForestAndDegrees(matrix, &scalar_parents,
                                            &scalar_degrees);
  } else if constexpr (explicitly_permute) {
    CoordinateMatrix<Field> reordered_matrix;
    PermuteMatrix(matrix, ordering_, &reordered_matrix);
    scalar_ldl::EliminationForestAndDegrees(reordered_matrix, &scalar_parents,
                                            &scalar_degrees);
  } else {
    BENCHMARK_SCOPED_TIMER_SECTION t2("EliminationForestAndDegrees");

    // Parallelize only if the specified ordering has the necessary information.
    // (We need to know a preliminary assembly tree structure to parallelize;
    // this can be obtained, e.g., from AMD).
    if ((max_threads > 1) && (ordering_.assembly_forest.roots.Size() > 0)) {
      scalar_ldl::ParallelEliminationForestAndDegrees(matrix, ordering_, &scalar_parents,
                                                      &scalar_degrees, &work);
    } else {
      scalar_ldl::EliminationForestAndDegrees(matrix, ordering_, &scalar_parents,
                                        &scalar_degrees);
    }
  }
  CATAMARI_STOP_TIMER(profile.scalar_elimination_forest);

  SymmetricOrdering fund_ordering;
  {
      BENCHMARK_SCOPED_TIMER_SECTION t2("FormFundamentalSupernodes");
      fund_ordering.permutation = ordering_.permutation;
      fund_ordering.inverse_permutation = ordering_.inverse_permutation;
      FormFundamentalSupernodes(scalar_parents, scalar_degrees,
                                &fund_ordering.supernode_sizes);
      OffsetScan(fund_ordering.supernode_sizes, &fund_ordering.supernode_offsets);
      CATAMARI_ASSERT(fund_ordering.supernode_offsets.Back() == matrix.NumRows(),
                      "Supernodes did not sum to the matrix size.");
  }
#ifdef CATAMARI_DEBUG
  if (!supernodal_ldl::ValidFundamentalSupernodes(
          matrix, ordering_, fund_ordering.supernode_sizes)) {
    std::cerr << "Invalid fundamental supernodes." << std::endl;
    return;
  }
#endif  // ifdef CATAMARI_DEBUG

  Buffer<Int> fund_member_to_index;
  MemberToIndex(matrix.NumRows(), fund_ordering.supernode_offsets,
                &fund_member_to_index);

  CATAMARI_START_TIMER(profile.supernodal_elimination_forest);
  const Int num_fund_supernodes = fund_ordering.supernode_sizes.Size();
  {
      BENCHMARK_SCOPED_TIMER_SECTION t2("ConvertFromScalarToSupernodalEliminationForest");
      ConvertFromScalarToSupernodalEliminationForest(
          num_fund_supernodes, scalar_parents, fund_member_to_index,
          &fund_ordering.assembly_forest.parents);
  }
  CATAMARI_STOP_TIMER(profile.supernodal_elimination_forest);

  // Construct the supernodal degrees from the scalar degrees.
  Buffer<Int> fund_supernode_degrees(num_fund_supernodes);
  for (Int supernode = 0; supernode < num_fund_supernodes; ++supernode) {
    const Int supernode_tail = fund_ordering.supernode_offsets[supernode] +
                               fund_ordering.supernode_sizes[supernode] - 1;
    fund_supernode_degrees[supernode] = scalar_degrees[supernode_tail];
  }

  CATAMARI_START_TIMER(profile.relax_supernodes);
  const SupernodalRelaxationControl& relax_control =
      control_.relaxation_control;
  if (relax_control.relax_supernodes) {
    BENCHMARK_SCOPED_TIMER_SECTION t2("RelaxSupernodes");
    RelaxSupernodes(fund_ordering, fund_supernode_degrees, relax_control,
                    &ordering_, supernode_degrees, &supernode_member_to_index_);
  } else {
    ordering_.supernode_sizes = fund_ordering.supernode_sizes;
    ordering_.supernode_offsets = fund_ordering.supernode_offsets;
    ordering_.assembly_forest.parents = fund_ordering.assembly_forest.parents;
    ordering_.assembly_forest.FillFromParents();

    supernode_member_to_index_ = fund_member_to_index;
    *supernode_degrees = fund_supernode_degrees;
  }

  CATAMARI_STOP_TIMER(profile.relax_supernodes);
}

template <class Field>
void Factorization<Field>::m_allocateFactors(const Buffer<Int> &supernode_degrees, Int index_block_size) {
    const auto sizes = CheckedFactorStorageSizes(ordering_.supernode_sizes, supernode_degrees,
        1, control_.algorithm != kLeftLookingLDL);
    const Int diagSize = sizes.diagonal, lowerSize = sizes.lower;
    const Int num_supernodes = supernode_degrees.Size();
    nnz_ = sizes.nonzeros;
    factor_storage_size_ = sizes.total();
    if (structure_only_) {
        factor_values_.data.Clear();
        factor_values_.Resize(0, 0);
        diagonal_factor_ = std::make_unique<DiagonalFactor<Field>>(
            ordering_.supernode_sizes, BlasMatrixView<Field>(), false);
        lower_factor_ = std::make_unique<LowerFactor<Field>>(
            ordering_.supernode_sizes, supernode_degrees, BlasMatrixView<Field>(), index_block_size, false);
        return;
    }
    const Int num_values = factor_storage_size_;
    auto &data = factor_values_.data;
    // Add 12.5% headroom when growing a recycled allocation. Keep first-time
    // allocations exact, including those of temporary block factors.
    const Int margin = num_values / 8;
    if (data.Capacity() && static_cast<UInt>(num_values) > data.Capacity()
        && num_values <= std::numeric_limits<Int>::max() - margin)
        data.Resize(num_values + margin);
    factor_values_.Resize(num_values, 1);
    // std::cout << "Lower factor size: " << diagSize << " + " << lowerSize << " = " << diagSize + lowerSize << std::endl;
    diagonal_factor_ = std::make_unique<DiagonalFactor<Field>>(ordering_.supernode_sizes,                    factor_values_.Submatrix(       0, 0,  diagSize, 1));
    lower_factor_    = std::make_unique<   LowerFactor<Field>>(ordering_.supernode_sizes, supernode_degrees, factor_values_.Submatrix(diagSize, 0, lowerSize, 1), index_block_size);

    // Modify the diagonal/lower block pointers to that their data is
    // interleaved to form contiguous frontal matrix columns.
    Int offset = 0;
    for (Int supernode = 0; supernode < num_supernodes; ++supernode) {
        auto &db = diagonal_factor_->blocks[supernode];
        auto &lb =    lower_factor_->blocks[supernode];
        if (db.Width() != lb.Width()) throw std::logic_error("Width mismatch");
        db.data = factor_values_.Data() + offset;
        lb.data = db.data + db.Height();
        db.leading_dim = lb.leading_dim = db.Height() + lb.Height();
        offset += db.Width() * (db.Height() + lb.Height());
    }
}

template <class Field>
template <class Matrix>
void Factorization<Field>::InitializeFactors(
    const Matrix& matrix,
    const Buffer<Int>& supernode_degrees) {
  BENCHMARK_SCOPED_TIMER_SECTION timer("InitializeFactors");

  CATAMARI_ASSERT(supernode_degrees.Size() == ordering_.supernode_sizes.Size(),
                  "Invalid supernode degrees size.");

  if (control_.legacy) { // Original, noninterleaved diagonal/lower block storage
    factor_storage_size_ = CheckedFactorStorageSizes(ordering_.supernode_sizes, supernode_degrees,
        1, control_.algorithm != kLeftLookingLDL).total();
    diagonal_factor_ = std::make_unique<DiagonalFactor<Field>>(ordering_.supernode_sizes                   );
    lower_factor_    = std::make_unique<   LowerFactor<Field>>(ordering_.supernode_sizes, supernode_degrees);
  }
  else m_allocateFactors(supernode_degrees);

  // Store the largest degree of the factorization for use in the solve phase.
  max_degree_ =
      *std::max_element(supernode_degrees.begin(), supernode_degrees.end());

  {
    if (get_max_num_tbb_threads() > 1) {
      BENCHMARK_SCOPED_TIMER_SECTION t2("ParallelFillStructureIndices");
      ParallelFillStructureIndices(matrix, ordering_, supernode_member_to_index_,
                           lower_factor_.get());
    } else {
      BENCHMARK_SCOPED_TIMER_SECTION t2("FillStructureIndices");
      FillStructureIndices(matrix, ordering_, supernode_member_to_index_,
                           lower_factor_.get());
    }
  }
  if (control_.algorithm == kLeftLookingLDL) {
    lower_factor_->FillIntersectionSizes(ordering_.supernode_sizes,
                                         supernode_member_to_index_);

    // Compute the maximum of the diagonal and subdiagonal update sizes.
    Int workspace_size = 0;
    Int scaled_transpose_size = 0;
    const Int num_supernodes = supernode_degrees.Size();
    for (Int supernode = 0; supernode < num_supernodes; ++supernode) {
      const Int supernode_size = ordering_.supernode_sizes[supernode];
      Int degree_remaining = supernode_degrees[supernode];
      const Int* intersect_sizes_beg =
          lower_factor_->IntersectionSizesBeg(supernode);
      const Int* intersect_sizes_end =
          lower_factor_->IntersectionSizesEnd(supernode);
      for (const Int* iter = intersect_sizes_beg; iter != intersect_sizes_end;
           ++iter) {
        const Int intersect_size = *iter;
        degree_remaining -= intersect_size;

        // Handle the space for the diagonal block update.
        workspace_size =
            std::max(workspace_size, CheckedSizeProduct(intersect_size, intersect_size, "left-looking workspace"));

        // Handle the space for the lower update.
        workspace_size =
            std::max(workspace_size, CheckedSizeProduct(intersect_size, degree_remaining, "left-looking workspace"));

        if (control_.factorization_type != kCholeskyFactorization) {
          // Increment the maximum scaled transpose size if necessary.
          scaled_transpose_size =
              std::max(scaled_transpose_size, CheckedSizeProduct(supernode_size, intersect_size, "left-looking workspace"));
        }
      }
    }
    left_looking_workspace_size_ = workspace_size;
    left_looking_scaled_transpose_size_ = scaled_transpose_size;
  } else {
    // Compute the maximum number of entries below the diagonal block of a
    // supernode.
    max_lower_block_size_ = 0;
    const Int num_supernodes = supernode_degrees.Size();
    for (Int supernode = 0; supernode < num_supernodes; ++supernode) {
      const Int lower_block_size =
          supernode_degrees[supernode] * ordering_.supernode_sizes[supernode];
      max_lower_block_size_ = std::max(max_lower_block_size_, lower_block_size);
    }
  }

  if (control_.factorization_type != kLDLAdjointFactorization) {
    // We currently only support supernodal pivoting with LDL^H fact'ns.
    control_.supernodal_pivoting = false;
  }
  if (control_.supernodal_pivoting) {
    const Int num_rows = matrix.NumRows();
    supernode_permutations_.Resize(num_rows, 1);
  }
}

template <class Field>
BlasMatrixView<Int> Factorization<Field>::SupernodePermutation(Int supernode) {
  const Int supernode_offset = ordering_.supernode_offsets[supernode];
  const Int supernode_size = ordering_.supernode_sizes[supernode];
  return supernode_permutations_.Submatrix(supernode_offset, 0, supernode_size,
                                           1);
}

template <class Field>
ConstBlasMatrixView<Int> Factorization<Field>::SupernodePermutation(
    Int supernode) const {
  const Int supernode_offset = ordering_.supernode_offsets[supernode];
  const Int supernode_size = ordering_.supernode_sizes[supernode];
  return supernode_permutations_.Submatrix(supernode_offset, 0, supernode_size,
                                           1);
}

template <class Field>
template <class Matrix>
void Factorization<Field>::InitialFactorizationSetup(
    const Matrix& matrix, scalar_ldl::EliminationForestWorkspace* workspace) {
  BENCHMARK_SCOPED_TIMER_SECTION timer("InitialFactorizationSetup");
  Buffer<Int> supernode_degrees;
  FormSupernodes(matrix, &supernode_degrees, workspace);
  CATAMARI_START_TIMER(profile.initialize_factors);
  InitializeFactors(matrix, supernode_degrees);
  CATAMARI_STOP_TIMER(profile.initialize_factors);
}

// Legacy!!!
template <class Field>
void Factorization<Field>::InitializeBlockColumn(
    Int supernode, const CoordinateMatrix<Field>& matrix) {
  BlasMatrixView<Field>& diagonal_block = diagonal_factor_->blocks[supernode];
  BlasMatrixView<Field>& lower_block = lower_factor_->blocks[supernode];

  const bool self_adjoint =
      control_.factorization_type != kLDLTransposeFactorization;
  const bool have_permutation = !ordering_.permutation.Empty();
  const Int supernode_start = ordering_.supernode_offsets[supernode];
  const Int supernode_size = ordering_.supernode_sizes[supernode];
  const Buffer<MatrixEntry<Field>>& entries = matrix.Entries();
  for (Int j = supernode_start; j < supernode_start + supernode_size; ++j) {
    const Int j_rel = j - supernode_start;
    const Int j_orig = have_permutation ? ordering_.inverse_permutation[j] : j;

    // Fill the diagonal block's column with zeros.
    Field* diag_column_ptr = diagonal_block.Pointer(0, j_rel);
    std::fill(diag_column_ptr, diag_column_ptr + supernode_size, Field{0});

    // Fill the lower block's column with zeros.
    Field* lower_column_ptr = lower_block.Pointer(0, j_rel);
    std::fill(lower_column_ptr, lower_column_ptr + lower_block.height,
              Field{0});

    // Insert the entries from the sparse matrix into this column.
    const Int row_beg = matrix.RowEntryOffset(j_orig);
    const Int row_end = matrix.RowEntryOffset(j_orig + 1);
    for (Int index = row_beg; index < row_end; ++index) {
      const MatrixEntry<Field>& entry = entries[index];
      const Int row =
          have_permutation ? ordering_.permutation[entry.column] : entry.column;
      if (row < supernode_start) {
        continue;
      }
      const Field value = self_adjoint ? Conjugate(entry.value) : entry.value;
      if (row < supernode_start + supernode_size) {
        diag_column_ptr[row - supernode_start] = value;
      } else {
        const Int rel_row = lower_factor_->FindScalarRow(supernode, row);
        lower_column_ptr[rel_row] = value;
      }
    }
  }
}

template <class Field>
template <class Matrix>
void Factorization<Field>::InitializeSymbolic(
    const Matrix& matrix, const SymmetricOrdering& manual_ordering,
    const Control<Field>& control, scalar_ldl::EliminationForestWorkspace* workspace,
    bool structure_only) {
  structure_only_ = structure_only;
  control_ = control;
  ordering_ = manual_ordering;

  // Invalidate sparsity-pattern-dependent caches
  // (Shouldn't actually be necessary since `SparseLDL::Factor`
  //  constructs a new `Factorization` object every time)
  work_estimates_.Clear();
  solve_postorder_.Clear();
  solve_accumulation_ready_ = false;
  solve_accumulation_groups_.clear();
  solve_accumulation_group_for_root_.Clear();
  solve_accumulation_owned_.Clear();
  solve_accumulation_offsets_.Clear();
  solve_accumulation_external_.clear();
  solve_profile_ = SolveProfile{};
  solve_subtree_begin_.Clear();
  solve_subtree_end_.Clear();
  shared_state_.schur_complements.Clear();
  shared_state_.schur_complement_storage.Clear();
  solve_shared_state_.schur_complements.Clear();
  solve_shared_state_.schur_complement_storage.Clear();
  shared_state_.cholesky_flowgraphs.clear();
  shared_state_.tbb_ctx.reset();

#ifdef CATAMARI_ENABLE_TIMERS
  profile.Reset();
#endif  // ifdef CATAMARI_ENABLE_TIMERS

  InitialFactorizationSetup(matrix, workspace);
}

template <class Field>
SparseLDLResult<Field> Factorization<Field>::Factor(
    const CoordinateMatrix<Field>& matrix,
    const SymmetricOrdering& manual_ordering, const Control<Field>& control,
    bool symbolic_only, scalar_ldl::EliminationForestWorkspace* workspace) {
  BENCHMARK_SCOPED_TIMER_SECTION timer("supernodal_ldl.Factorization.Factor");
  InitializeSymbolic(matrix, manual_ordering, control, workspace);

  SparseLDLResult<Field> result;
  if (symbolic_only) return result;

  if (control_.algorithm == kLeftLookingLDL) {
    result = LeftLooking(matrix);
  } else {
    result = RightLooking(matrix);
  }

#ifdef CATAMARI_ENABLE_TIMERS
  std::cout << profile << std::endl;
#endif  // ifdef CATAMARI_ENABLE_TIMERS

  return result;
}

// TODO(Jack Poulson): Check that the previous factorization had an identical
// sparsity pattern.
template <class Field>
SparseLDLResult<Field> Factorization<Field>::RefactorWithFixedSparsityPattern(
    const CoordinateMatrix<Field>& matrix) {
  RequireNumericStorage();
#ifdef CATAMARI_ENABLE_TIMERS
  profile.Reset();
#endif  // ifdef CATAMARI_ENABLE_TIMERS
  SparseLDLResult<Field> result;
  if (control_.algorithm == kLeftLookingLDL) {
    result = LeftLooking(matrix);
  } else {
    // Legacy implementation that reads data from `matrix` rather than using the conversion plan!
    if (!control_.legacy) throw std::runtime_error("Called a legacy factorization routine with a non-legacy control setting!");
#ifdef CATAMARI_OPENMP
    result = OpenMPRightLookingLegacy(matrix);
#else
    throw std::runtime_error("Legacy factorization code requires OpenMP support!");
#endif
  }

#ifdef CATAMARI_ENABLE_TIMERS
  std::cout << profile << std::endl;
#endif  // ifdef CATAMARI_ENABLE_TIMERS

  return result;
}

template <class Field>
SparseLDLResult<Field> Factorization<Field>::RefactorWithFixedSparsityPattern(
    const CoordinateMatrix<Field>& matrix, const Control<Field>& control) {
    throw std::runtime_error("Disabled");
}

template <class Field>
Int Factorization<Field>::NumRows() const {
  return supernode_member_to_index_.Size();
}

template <class Field>
const Buffer<Int>& Factorization<Field>::Permutation() const {
  return ordering_.permutation;
}

template <class Field>
const Buffer<Int>& Factorization<Field>::InversePermutation() const {
  return ordering_.inverse_permutation;
}

}  // namespace supernodal_ldl
}  // namespace catamari

#endif  // ifndef CATAMARI_SPARSE_LDL_SUPERNODAL_FACTORIZATION_COMMON_IMPL_H_
