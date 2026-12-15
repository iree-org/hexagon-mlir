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
    registry.insert<arith::ArithDialect, memref::MemRefDialect,
                    scf::SCFDialect, mlir::hexagonmem::HexagonMemDialect>();
  }

  void runOnOperation() override;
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

  return canLowerCopyToDMA(sourceMemRefType, targetMemRefType);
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

  // A copy with a static size of 0 copies nothing:
  // delete the no-op
  if (llvm::is_contained(sourceMemRefType.getShape(), 0) ||
      llvm::is_contained(targetMemRefType.getShape(), 0)) {
    rewriter.eraseOp(copyOp);
    return;
  }

  // The number of rows, i.e. the size of the leading dimension, which is the
  // only one that may be dynamic. A rank-0 memref is a single element.
  std::optional<int64_t> staticNumRows;
  if (rank == 0) {
    staticNumRows = 1;
  } else {
    for (MemRefType type : {sourceMemRefType, targetMemRefType}) {
      int64_t size = type.getDimSize(0);
      if (!ShapedType::isDynamic(size))
        staticNumRows = size;
    }
  }
  auto createNumRows = [&]() -> Value {
    if (staticNumRows)
      return getI32Const(loc, rewriter, *staticNumRows);
    return memref::DimOp::create(rewriter, loc, source, zero);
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
  SmallVector<Value, 8> tileIndices(rank, zero);
  SmallVector<Value, 2> zeroIndex(1, zero);

  auto emitDMA = [loc, &rewriter, &tagAlloc, &tagIndex](
                     Value src, Value dst, SmallVector<Value, 8> srcIndices,
                     SmallVector<Value, 8> destIndices, Value numElements,
                     Value stride, Value width) {
    memref::DmaStartOp::create(rewriter, loc, src, srcIndices, dst, destIndices,
                               numElements, tagAlloc, tagIndex, stride, width);
    memref::DmaWaitOp::create(rewriter, loc, tagAlloc, tagIndex, numElements);
  };

  if ((rank > 2) && (!isContiguousMemrefType(sourceMemRefType) ||
                     !isContiguousMemrefType(targetMemRefType))) {
    createTagAlloc();

    // Generate nested loops for dimensions beyond the last two
    SmallVector<Value, 8> loopIvs;
    scf::ForOp outerLoop;
    scf::ForOp curLoop;

    // Create inner loops for the remaining (rank - 2) dimensions
    for (int64_t i = 0; i < rank - 2; ++i) {
      Value upperBound =
          i == 0 ? createNumRows()
                 : getI32Const(loc, rewriter, sourceMemRefType.getDimSize(i));
      curLoop = scf::ForOp::create(rewriter, loc, zero, upperBound, one);
      rewriter.setInsertionPointToStart(curLoop.getBody());
      loopIvs.push_back(curLoop.getInductionVar());

      if (i == 0) {
        outerLoop = curLoop; // The first loop is the outermost loop
      }
    }

    SmallVector<OpFoldResult> offsets(rank, rewriter.getIndexAttr(0));
    SmallVector<OpFoldResult> sizes(rank, rewriter.getIndexAttr(1));
    SmallVector<OpFoldResult> strides(rank, rewriter.getIndexAttr(1));

    for (int64_t i = 0; i < loopIvs.size(); ++i) {
      offsets[i] = loopIvs[i];
      tileIndices[i] = loopIvs[i];
    }

    // if transfer from DDR to VTCM
    // (sourceMemSpace == DEFAULT_DDR_ADDRESS_SPACE && targetMemSpace ==
    // VTCM_ADDRESS_SPACE)
    if (sourceMemSpace == DEFAULT_DDR_ADDRESS_SPACE &&
        targetMemSpace == VTCM_ADDRESS_SPACE) {
      int64_t numElements = targetStrides[rank - 3];
      Value numElementsVal =
          arith::ConstantIndexOp::create(rewriter, loc, numElements);
      auto shape = targetMemRefType.getShape();
      sizes[rank - 1] = rewriter.getIndexAttr(shape[rank - 1]);
      sizes[rank - 2] = rewriter.getIndexAttr(shape[rank - 2]);

      auto srcStride = memref::SubViewOp::create(rewriter, loc, source, offsets,
                                                 sizes, strides);
      int64_t stride = 0, width = 0;
      bool found =
          isStridedMultiDimMemrefType(sourceMemRefType, stride, width) ||
          isStridedMultiDimMemrefType(targetMemRefType, stride, width);
      assert(found && "Expected at least one strided multi-dim memref");
      emitDMA(srcStride, target, zeroIndices, tileIndices, numElementsVal,
              getI32Const(loc, rewriter, stride),
              getI32Const(loc, rewriter, width));
    } else {
      int64_t numElements = sourceStrides[rank - 3];
      Value numElementsVal =
          arith::ConstantIndexOp::create(rewriter, loc, numElements);
      auto shape = sourceMemRefType.getShape();
      sizes[rank - 1] = rewriter.getIndexAttr(shape[rank - 1]);
      sizes[rank - 2] = rewriter.getIndexAttr(shape[rank - 2]);

      auto dstStride = memref::SubViewOp::create(rewriter, loc, target, offsets,
                                                 sizes, strides);
      int64_t stride = 0, width = 0;
      bool found =
          isStridedMultiDimMemrefType(sourceMemRefType, stride, width) ||
          isStridedMultiDimMemrefType(targetMemRefType, stride, width);
      assert(found && "Expected at least one strided multi-dim memref");
      emitDMA(source, dstStride, tileIndices, zeroIndices, numElementsVal,
              getI32Const(loc, rewriter, stride),
              getI32Const(loc, rewriter, width));
    }

    // Deallocate tag buffer
    rewriter.setInsertionPointAfter(outerLoop);
    memref::DeallocOp::create(rewriter, loc, tagAlloc);
  } else {
    int64_t rowElements = 1;
    for (int64_t size : sourceMemRefType.getShape().drop_front(rank > 0))
      rowElements *= size;
    Value numElements;
    if (staticNumRows) {
      createTagAlloc();
      numElements = getI32Const(loc, rewriter, *staticNumRows * rowElements);
    } else {
      // Copy nothing if there are no rows
      Value numRows = createNumRows();
      Value hasRows = arith::CmpIOp::create(
          rewriter, loc, arith::CmpIPredicate::ne, numRows, zero);
      auto ifOp = scf::IfOp::create(rewriter, loc, hasRows);
      rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
      createTagAlloc();
      numElements = arith::MulIOp::create(
          rewriter, loc, numRows, getI32Const(loc, rewriter, rowElements));
    }
    if (isContiguousMemrefType(sourceMemRefType) &&
        isContiguousMemrefType(targetMemRefType)) {

      memref::DmaStartOp::create(rewriter, loc, copyOp.getSource(), zeroIndices,
                                 copyOp.getTarget(), zeroIndices, numElements,
                                 tagAlloc, zeroIndex);
      memref::DmaWaitOp::create(rewriter, loc, tagAlloc, tagIndex, numElements);
    } else {
      int64_t stride = 0, width = 0;
      bool found =
          isStridedMultiDimMemrefType(sourceMemRefType, stride, width) ||
          isStridedMultiDimMemrefType(targetMemRefType, stride, width);
      assert(found && "Expected at least one strided multi-dim memref");
      memref::DmaStartOp::create(rewriter, loc, copyOp.getSource(), zeroIndices,
                                 copyOp.getTarget(), zeroIndices, numElements,
                                 tagAlloc, zeroIndex,
                                 getI32Const(loc, rewriter, stride),
                                 getI32Const(loc, rewriter, width));
      memref::DmaWaitOp::create(rewriter, loc, tagAlloc, tagIndex, numElements);
    }

    // Deallocate tag buffer
    memref::DeallocOp::create(rewriter, loc, tagAlloc);
  }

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
