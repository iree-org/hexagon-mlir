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

static Value getI32Const(Location loc, IRRewriter &rewriter, int val) {
  return arith::ConstantIndexOp::create(rewriter, loc, val);
}

/// Decides how to lower `op`, from its types alone.
template <typename CopyOpTy> static CopyToDMA classifyCopy(CopyOpTy op) {
  auto sourceType = op.getSource().getType();
  auto targetType = op.getTarget().getType();

  if (isa<crouton::CroutonType>(sourceType) ||
      isa<crouton::CroutonType>(targetType))
    return CopyToDMA::Never;

  auto sourceMemRefType = dyn_cast<MemRefType>(sourceType);
  auto targetMemRefType = dyn_cast<MemRefType>(targetType);

  assert(sourceMemRefType && targetMemRefType &&
         "Expected Memref type as source and target to copy op");

  return classifyCopyToDMA(sourceMemRefType, targetMemRefType);
}

/// The sizes of a copy.
struct CopySizes {
  SmallVector<Value> sizes;
  /// Whether no size is 0. Null if all sizes are static.
  Value hasElements;
};

/// Creates the sizes of a copy. A size is static if either side gives it.
static CopySizes createSizes(Location loc, IRRewriter &rewriter, Value source,
                             Value target, Value zero) {
  auto sourceType = cast<MemRefType>(source.getType());
  auto targetType = cast<MemRefType>(target.getType());
  CopySizes result;
  for (int64_t i = 0; i < sourceType.getRank(); ++i) {
    int64_t staticSize = sourceType.getDimSize(i);
    if (ShapedType::isDynamic(staticSize))
      staticSize = targetType.getDimSize(i);
    if (ShapedType::isStatic(staticSize)) {
      result.sizes.push_back(getI32Const(loc, rewriter, staticSize));
      continue;
    }
    Value index = i == 0 ? zero : getI32Const(loc, rewriter, i);
    Value size = memref::DimOp::create(rewriter, loc, source, index);
    result.sizes.push_back(size);
    Value isNonZero = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ne, size, zero);
    result.hasElements = result.hasElements
                             ? arith::AndIOp::create(
                                   rewriter, loc, result.hasElements, isNonZero)
                             : isNonZero;
  }
  return result;
}

/// Returns the side that is not contiguous, or null if both are. At most one
/// side is not: a strided view in DDR (see classifyCopyToDMA).
static Value getStridedView(Value source, Value target) {
  for (Value view : {source, target})
    if (!isContiguousMemrefType(cast<MemRefType>(view.getType())))
      return view;
  return nullptr;
}

/// Continues in a branch that skips an empty copy at run time, if the sizes
/// are not all static.
static void enterIfHasElements(Location loc, IRRewriter &rewriter,
                               Value hasElements) {
  if (!hasElements)
    return;
  auto ifOp = scf::IfOp::create(rewriter, loc, hasElements);
  rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
}

/// Emits the DMAs for a copy that has elements. `stridedView` is the side that
/// is not contiguous, or null. It must be made of rows, `rowStride` apart.
/// `rowStride` is only used if the rank is >= 2.
static void emitDMA(Location loc, IRRewriter &rewriter, Value source,
                    Value target, ArrayRef<Value> sizes, Value stridedView,
                    Value rowStride, Value zero, Value one) {
  int64_t rank = sizes.size();

  // The tag buffer for DMA operations.
  auto tagType = MemRefType::get({1}, rewriter.getI32Type());
  Value tagAlloc = memref::AllocOp::create(rewriter, loc, tagType);

  // Reuse shared constants for tag and index access
  SmallVector<Value, 1> tagIndex = {zero};
  SmallVector<Value, 8> zeroIndices(rank, zero);

  if (!stridedView || rank <= 1) {
    // Both sides are contiguous, or the strided view is a single element or a
    // single row: one 1-D DMA.
    Value numElements =
        sizes.empty() ? getI32Const(loc, rewriter, 1) : sizes.front();
    for (Value size : llvm::drop_begin(sizes, sizes.empty() ? 0 : 1))
      numElements =
          rewriter.createOrFold<arith::MulIOp>(loc, numElements, size);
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

    Value numElements = rewriter.createOrFold<arith::MulIOp>(
        loc, sizes[rank - 2], sizes[rank - 1]);
    memref::DmaStartOp::create(rewriter, loc, dmaSource, sourceIndices,
                               dmaTarget, targetIndices, numElements, tagAlloc,
                               tagIndex, rowStride, sizes[rank - 1]);
    memref::DmaWaitOp::create(rewriter, loc, tagAlloc, tagIndex, numElements);
    if (outerLoop)
      rewriter.setInsertionPointAfter(outerLoop);
  }

  // Deallocate tag buffer
  memref::DeallocOp::create(rewriter, loc, tagAlloc);
}

/// Lowers a copy classified as CopyToDMA::Always.
template <typename CopyOpTy>
static void replaceWithDMA(CopyOpTy copyOp, IRRewriter &rewriter, Value zero,
                           Value one) {
  rewriter.setInsertionPoint(copyOp);
  Location loc = copyOp.getLoc();
  Value source = copyOp.getSource();
  Value target = copyOp.getTarget();

  // No elements: the copy is a no-op.
  if (llvm::is_contained(cast<MemRefType>(source.getType()).getShape(), 0) ||
      llvm::is_contained(cast<MemRefType>(target.getType()).getShape(), 0)) {
    DBG("erased, the copy has no elements: " << *copyOp.getOperation());
    rewriter.eraseOp(copyOp);
    return;
  }

  auto [sizes, hasElements] = createSizes(loc, rewriter, source, target, zero);

  // The classification guarantees that the row stride is static.
  Value stridedView = getStridedView(source, target);
  Value rowStride;
  if (stridedView && sizes.size() >= 2) {
    auto viewType = cast<MemRefType>(stridedView.getType());
    int64_t stride = viewType.getStridesAndOffset().first[sizes.size() - 2];
    assert(ShapedType::isStatic(stride) && "expected a static row stride");
    rowStride = getI32Const(loc, rewriter, stride);
  }

  enterIfHasElements(loc, rewriter, hasElements);
  emitDMA(loc, rewriter, source, target, sizes, stridedView, rowStride, zero,
          one);
  rewriter.eraseOp(copyOp);
}

/// Lowers a copy classified as CopyToDMA::RuntimeChecked: a DMA if, at run
/// time, the strided view is made of rows, else the original copy.
template <typename CopyOpTy>
static void replaceWithRuntimeCheckedDMA(CopyOpTy copyOp, IRRewriter &rewriter,
                                         Value zero, Value one) {
  rewriter.setInsertionPoint(copyOp);
  Location loc = copyOp.getLoc();
  Value source = copyOp.getSource();
  Value target = copyOp.getTarget();

  auto [sizes, hasElements] = createSizes(loc, rewriter, source, target, zero);
  int64_t rank = sizes.size();

  Value stridedView = getStridedView(source, target);
  assert(stridedView && "only a strided view needs a check");

  // A stride is static if the type gives it, else read from the view.
  SmallVector<int64_t> staticStrides =
      cast<MemRefType>(stridedView.getType()).getStridesAndOffset().first;
  memref::ExtractStridedMetadataOp metadata;
  auto createStride = [&](int64_t i) -> Value {
    if (ShapedType::isStatic(staticStrides[i]))
      return getI32Const(loc, rewriter, staticStrides[i]);
    if (!metadata)
      metadata =
          memref::ExtractStridedMetadataOp::create(rewriter, loc, stridedView);
    return metadata.getStrides()[i];
  };

  // Innermost stride == 1: a row is one run of memory.
  Value isRows = rewriter.createOrFold<arith::CmpIOp>(
      loc, arith::CmpIPredicate::eq, createStride(rank - 1), one);
  // Row stride >= row width: the rows of a slab don't overlap.
  Value rowStride;
  if (rank >= 2) {
    rowStride = createStride(rank - 2);
    Value isApart = rewriter.createOrFold<arith::CmpIOp>(
        loc, arith::CmpIPredicate::sge, rowStride, sizes[rank - 1]);
    isRows = rewriter.createOrFold<arith::AndIOp>(loc, isRows, isApart);
  }

  enterIfHasElements(loc, rewriter, hasElements);
  auto ifOp = scf::IfOp::create(rewriter, loc, isRows, /*withElseRegion=*/true);
  // Not rows: keep the copy.
  rewriter.setInsertionPointToStart(&ifOp.getElseRegion().front());
  rewriter.clone(*copyOp.getOperation());
  // Rows: use the DMA.
  rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
  emitDMA(loc, rewriter, source, target, sizes, stridedView, rowStride, zero,
          one);
  rewriter.eraseOp(copyOp);
}

void HexmemCpyToDMAPass::runOnOperation() {
  auto funcOp = getOperation();
  IRRewriter rewriter(&getContext());
  SmallVector<std::pair<Operation *, CopyToDMA>> candidates;

  auto addCandidate = [&](auto op) {
    CopyToDMA lowering = classifyCopy(op);
    if (lowering == CopyToDMA::Never)
      return;
    DBG("selected candidate: " << op);
    candidates.emplace_back(op.getOperation(), lowering);
  };
  funcOp.walk([&](hexagonmem::CopyOp op) { addCandidate(op); });
  funcOp.walk([&](memref::CopyOp op) { addCandidate(op); });

  if (candidates.empty())
    return;

  // Create shared constants at the function entry, reused across all DMA
  // replacements to avoid duplicate arith.constant ops.
  auto loc = funcOp.getLoc();
  rewriter.setInsertionPointToStart(&funcOp.getFunctionBody().front());
  Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);

  for (auto [op, lowering] : candidates) {
    auto replace = [&, lowering = lowering](auto copyOp) {
      if (lowering == CopyToDMA::Always)
        replaceWithDMA(copyOp, rewriter, zero, one);
      else
        replaceWithRuntimeCheckedDMA(copyOp, rewriter, zero, one);
    };
    if (auto hexOp = dyn_cast<hexagonmem::CopyOp>(op))
      replace(hexOp);
    else
      replace(cast<memref::CopyOp>(op));
  }
}
} // namespace

std::unique_ptr<InterfacePass<mlir::FunctionOpInterface>>
hexagon::createHexmemCpyToDMAPass() {
  return std::make_unique<HexmemCpyToDMAPass>();
}
