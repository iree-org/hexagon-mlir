//===- HexmemCpyToDMA.cpp - hexagonmem.copy to memref.dma* conversion ====-===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// This file implements rewriting of hexagonmem.copy and memref.copy ops to
// memref.dma* ops
//
//===----------------------------------------------------------------------===//

#include "hexagon/Common/Common.h"
#include "hexagon/Conversion/LinalgToLLVM/LinalgToLLVM.h"
#include "hexagon/Dialect/HexagonMem/IR/HexagonMemDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/Utils/MemRefUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "hexmem-cpy-to-dma"
#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")
#define DBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
using namespace hexagon;

#define GEN_PASS_DEF_HEXMEMCPYTODMA
#include "hexagon/Conversion/LinalgToLLVM/Passes.h.inc"

namespace {

struct HexmemCpyToDMAPass
    : public ::impl::HexmemCpyToDMABase<HexmemCpyToDMAPass> {

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, memref::MemRefDialect, scf::SCFDialect,
                    mlir::hexagonmem::HexagonMemDialect>();
  }

  void runOnOperation() override;
};

/// Records the operations a builder inserts.
struct InsertedOps : public OpBuilder::Listener {
  void notifyOperationInserted(Operation *op,
                               OpBuilder::InsertPoint previous) override {
    ops.push_back(op);
  }
  SmallVector<Operation *> ops;
};

static Value getI32Const(Location loc, IRRewriter &rewriter, int val) {
  return arith::ConstantIndexOp::create(rewriter, loc, val);
}

template <typename CopyOpTy> static bool isValidCandidate(CopyOpTy op) {
  auto sourceType = op.getSource().getType();
  auto targetType = op.getTarget().getType();

  if (isa<crouton::CroutonType>(sourceType) ||
      isa<crouton::CroutonType>(targetType))
    return false;

  auto sourceMemRefType = dyn_cast<MemRefType>(sourceType);
  auto targetMemRefType = dyn_cast<MemRefType>(targetType);

  assert(sourceMemRefType && targetMemRefType &&
         "Expected Memref type as source and target to copy op");

  return canPotentiallyLowerCopyToDMA(sourceMemRefType, targetMemRefType);
}

template <typename CopyOpTy>
void replaceWithDMA(CopyOpTy copyOp, FunctionOpInterface funcOp,
                    IRRewriter &rewriter, Value zero, Value one) {
  rewriter.setInsertionPoint(copyOp.getOperation());
  auto loc = copyOp->getLoc();
  auto source = copyOp.getSource();
  auto target = copyOp.getTarget();

  auto sourceType = source.getType();
  auto targetType = target.getType();
  assert(isa<MemRefType>(sourceType) && isa<MemRefType>(targetType));

  MemRefType sourceMemRefType = cast<MemRefType>(sourceType);
  MemRefType targetMemRefType = cast<MemRefType>(targetType);
  int64_t rank = sourceMemRefType.getRank();

  // Extract strides and offsets for source and target memrefs
  SmallVector<int64_t, 4> sourceStrides, targetStrides;
  int64_t srcOffset, targetOffset;

  if (failed(sourceMemRefType.getStridesAndOffset(sourceStrides, srcOffset)) ||
      failed(targetMemRefType.getStridesAndOffset(targetStrides, targetOffset)))
    return;

  int sourceMemSpace, targetMemSpace;
  // Unknown memory space - don't lower
  if (!(isMemorySpaceIntTypeOrDefault(sourceMemRefType, sourceMemSpace)) ||
      !(isMemorySpaceIntTypeOrDefault(targetMemRefType, targetMemSpace)))
    return;

  // All early returns above are before any IR modification.

  // The size of dimension `i`: static if either side gives it.
  // not strictly necessary for correctness, but will make the conditions
  // checked later (for dynamic sizes) fold away as constants
  auto getStaticDimSize = [&](int64_t i) -> std::optional<int64_t> {
    for (MemRefType type : {sourceMemRefType, targetMemRefType})
      if (!ShapedType::isDynamic(type.getDimSize(i)))
        return type.getDimSize(i);
    return std::nullopt;
  };
  // Created once, where first needed: that point dominates every later use.
  SmallVector<Value> dimSizes(rank);
  auto createDimSize = [&](int64_t i) -> Value {
    if (dimSizes[i])
      return dimSizes[i];
    if (std::optional<int64_t> size = getStaticDimSize(i))
      return dimSizes[i] = getI32Const(loc, rewriter, *size);
    Value index = i == 0 ? zero : getI32Const(loc, rewriter, i);
    return dimSizes[i] = memref::DimOp::create(rewriter, loc, source, index);
  };

  // At most one side is not contiguous: a strided view in DDR (see
  // canPotentiallyLowerCopyToDMA). The DMA takes its row stride.
  Value stridedView;
  ArrayRef<int64_t> viewStrides;
  if (!isContiguousMemrefType(sourceMemRefType)) {
    stridedView = source;
    viewStrides = sourceStrides;
  } else if (!isContiguousMemrefType(targetMemRefType)) {
    stridedView = target;
    viewStrides = targetStrides;
  }

  // The stride of dimension `i` of the strided view: static if its type
  // gives it, else read from the view at run time.
  memref::ExtractStridedMetadataOp metadata;
  SmallVector<Value> strideValues(rank);
  auto createStride = [&](int64_t i) -> Value {
    if (strideValues[i])
      return strideValues[i];
    if (!ShapedType::isDynamic(viewStrides[i]))
      return strideValues[i] = getI32Const(loc, rewriter, viewStrides[i]);
    if (!metadata)
      metadata =
          memref::ExtractStridedMetadataOp::create(rewriter, loc, stridedView);
    return strideValues[i] = metadata.getStrides()[i];
  };

  // The tag buffer for DMA operations.
  Value tagAlloc;
  auto createTagAlloc = [&]() {
    auto tagType = MemRefType::get({1}, rewriter.getI32Type());
    tagAlloc = memref::AllocOp::create(rewriter, loc, tagType);
  };

  // Reuse shared constants for tag and index access
  SmallVector<Value, 1> tagIndex = {zero};
  SmallVector<Value, 8> zeroIndices(rank, zero);

  // The conditions below are built with createOrFold, so those on static
  // sizes and strides fold to constants. Record the ops created, to erase
  // those left unused once the conditions have folded.
  InsertedOps inserted;
  OpBuilder::Listener *previousListener = rewriter.getListener();
  rewriter.setListener(&inserted);
  // helper for removal called later, before we return
  auto eraseUnusedInsertedOps = [&]() {
    rewriter.setListener(previousListener);
    for (Operation *op : llvm::reverse(inserted.ops))
      if (isOpTriviallyDead(op))
        rewriter.eraseOp(op);
  };
  // condition creation helpers
  auto createCmpFold = [&](arith::CmpIPredicate predicate, Value lhs,
                           Value rhs) -> Value {
    return rewriter.createOrFold<arith::CmpIOp>(loc, predicate, lhs, rhs);
  };
  auto createAndFold = [&](Value lhs, Value rhs) -> Value {
    if (!lhs)
      return rhs;
    return rewriter.createOrFold<arith::AndIOp>(loc, lhs, rhs);
  };
  auto createMulFold = [&](Value lhs, Value rhs) -> Value {
    if (!lhs)
      return rhs;
    return rewriter.createOrFold<arith::MulIOp>(loc, lhs, rhs);
  };

  // Whether there is something to copy: no size is 0.
  SmallVector<Value> sizes;
  Value hasElements;
  for (int64_t i = 0; i < rank; ++i) {
    sizes.push_back(createDimSize(i));
    // Size != 0: dimension `i` has at least one element.
    hasElements =
        createAndFold(hasElements, createCmpFold(arith::CmpIPredicate::ne,
                                                 sizes.back(), zero));
  }

  // Whether the strided view can be copied as rows, one 2-D slab of its two
  // innermost dimensions at a time.
  Value isRows;
  if (stridedView) {
    // Innermost stride == 1: a row is one run of memory.
    isRows =
        createCmpFold(arith::CmpIPredicate::eq, createStride(rank - 1), one);
    // Row stride >= row width: the rows of a slab don't overlap.
    if (rank >= 2)
      isRows = createAndFold(isRows, createCmpFold(arith::CmpIPredicate::sge,
                                                   createStride(rank - 2),
                                                   createDimSize(rank - 1)));
  }
  // check which checks folded away and which branches we need to emit

  // Never has elements: the copy is a no-op, erase it.
  if (hasElements && matchPattern(hasElements, m_Zero())) {
    DBG("erased, the copy has no elements: " << *copyOp.getOperation());
    eraseUnusedInsertedOps();
    rewriter.eraseOp(copyOp);
    return;
  }
  // Never rows: keep the copy.
  if (isRows && matchPattern(isRows, m_Zero())) {
    DBG("not lowered, the view is not rows: " << *copyOp.getOperation());
    eraseUnusedInsertedOps();
    return;
  }

  // Not known: check at run time.
  if (hasElements && !matchPattern(hasElements, m_One())) {
    auto ifOp = scf::IfOp::create(rewriter, loc, hasElements);
    rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
    // insertion to if has elements to copy
    // no need for else branch: nothing to do for 0-sized copy
  }
  // Not known: check at run time
  if (isRows && !matchPattern(isRows, m_One())) {
    auto ifOp =
        scf::IfOp::create(rewriter, loc, isRows, /*withElseRegion=*/true);
    rewriter.setInsertionPointToStart(&ifOp.getElseRegion().front());
    // Keep the copy as fallback if, at run time, the view is not rows.
    rewriter.clone(*copyOp.getOperation());
    // Continue in the branch that uses the DMA.
    rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
  }

  createTagAlloc();

  if (!stridedView || rank == 1) {
    // Both sides are contiguous, or the strided view of rank 1 passed the
    // check above and so is contiguous: one 1-D DMA.
    Value numElements;
    for (Value size : sizes)
      numElements = createMulFold(numElements, size);
    if (!numElements)
      numElements = getI32Const(loc, rewriter, 1);
    memref::DmaStartOp::create(rewriter, loc, source, zeroIndices, target,
                               zeroIndices, numElements, tagAlloc, tagIndex);
    memref::DmaWaitOp::create(rewriter, loc, tagAlloc, tagIndex, numElements);
  } else {
    // One 2-D DMA per slab, in a loop nest over the dimensions outside it.
    SmallVector<Value, 8> slabIndices(rank, zero);
    Operation *outerLoop = nullptr;
    // loop over outer dims
    for (int64_t i = 0; i < rank - 2; ++i) {
      auto loop = scf::ForOp::create(rewriter, loc, zero, sizes[i], one);
      if (!outerLoop)
        outerLoop = loop;
      rewriter.setInsertionPointToStart(loop.getBody());
      slabIndices[i] = loop.getInductionVar();
    }

    // The slab of the strided view. The contiguous side is addressed through
    // the indices of the DMA instead.
    Value slab = stridedView;
    if (rank > 2) {
      SmallVector<OpFoldResult> offsets(rank, rewriter.getIndexAttr(0));
      for (int64_t i = 0; i < rank - 2; ++i)
        offsets[i] = slabIndices[i];
      SmallVector<OpFoldResult> slabSizes(rank, rewriter.getIndexAttr(1));
      slabSizes[rank - 2] = getAsOpFoldResult(sizes[rank - 2]);
      slabSizes[rank - 1] = getAsOpFoldResult(sizes[rank - 1]);
      SmallVector<OpFoldResult> unitStrides(rank, rewriter.getIndexAttr(1));
      slab = memref::SubViewOp::create(rewriter, loc, stridedView, offsets,
                                       slabSizes, unitStrides);
    }
    bool sourceIsStrided = stridedView == source;
    Value dmaSource = sourceIsStrided ? slab : source;
    Value dmaTarget = sourceIsStrided ? target : slab;
    ArrayRef<Value> sourceIndices = sourceIsStrided ? zeroIndices : slabIndices;
    ArrayRef<Value> targetIndices = sourceIsStrided ? slabIndices : zeroIndices;

    Value numElements = createMulFold(sizes[rank - 2], sizes[rank - 1]);
    memref::DmaStartOp::create(rewriter, loc, dmaSource, sourceIndices,
                               dmaTarget, targetIndices, numElements, tagAlloc,
                               tagIndex, createStride(rank - 2),
                               sizes[rank - 1]);
    memref::DmaWaitOp::create(rewriter, loc, tagAlloc, tagIndex, numElements);
    if (outerLoop)
      rewriter.setInsertionPointAfter(outerLoop);
  }

  // Deallocate tag buffer
  memref::DeallocOp::create(rewriter, loc, tagAlloc);
  eraseUnusedInsertedOps();

  // Erase the original copy operation
  rewriter.eraseOp(copyOp);
}

void HexmemCpyToDMAPass::runOnOperation() {
  auto funcOp = getOperation();
  IRRewriter rewriter(&getContext());
  SmallVector<Operation *> candidates;

  funcOp.walk([&](hexagonmem::CopyOp op) {
    if (isValidCandidate(op)) {
      DBG("selected candidate: " << op);
      candidates.push_back(op.getOperation());
    }
    return WalkResult::advance();
  });

  funcOp.walk([&](memref::CopyOp op) {
    if (isValidCandidate(op)) {
      DBG("selected candidate: " << op);
      candidates.push_back(op.getOperation());
    }
    return WalkResult::advance();
  });

  if (candidates.empty())
    return;

  // Create shared constants at the function entry, reused across all DMA
  // replacements to avoid duplicate arith.constant ops.
  auto loc = funcOp.getLoc();
  rewriter.setInsertionPointToStart(&funcOp.getFunctionBody().front());
  Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);

  for (auto *op : candidates) {
    if (auto hexOp = dyn_cast<hexagonmem::CopyOp>(op))
      replaceWithDMA(hexOp, funcOp, rewriter, zero, one);
    else if (auto memOp = dyn_cast<memref::CopyOp>(op))
      replaceWithDMA(memOp, funcOp, rewriter, zero, one);
  }
}
} // namespace

std::unique_ptr<InterfacePass<mlir::FunctionOpInterface>>
hexagon::createHexmemCpyToDMAPass() {
  return std::make_unique<HexmemCpyToDMAPass>();
}
