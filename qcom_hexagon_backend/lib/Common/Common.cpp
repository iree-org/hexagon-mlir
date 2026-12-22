//===- Common.cpp - defines some common types and functions ---------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//

#include "hexagon/Common/Common.h"
#include "hexagon/Dialect/Crouton/IR/CroutonDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/MemRef/Utils/MemRefUtils.h"
#include "mlir/IR/BuiltinTypes.h"
namespace mlir {
namespace hexagon {

bool isMemorySpaceIntTypeOrDefault(MemRefType type, int &memSpaceID) {
  auto memSpace = type.getMemorySpace();
  if (memSpace) {
    if (!llvm::isa<IntegerAttr>(memSpace))
      return false;
    memSpaceID = type.getMemorySpaceAsInt();
  } else
    memSpaceID = DEFAULT_DDR_ADDRESS_SPACE; // Default memory-space
  return true;
}

bool isInVTCMAddressSpace(MemRefType type) {
  int addrSpace;
  if (isMemorySpaceIntTypeOrDefault(type, addrSpace)) {
    return addrSpace == VTCM_ADDRESS_SPACE;
  }
  return false;
}

/// Returns `type` with a dynamic leading dimension set to 2, if that is its
/// only dynamic dimension. Any other type is returned as is.
static MemRefType withStaticLeadingDim(MemRefType type) {
  ArrayRef<int64_t> shape = type.getShape();
  if (shape.empty() || !ShapedType::isDynamic(shape.front()) ||
      llvm::any_of(shape.drop_front(), ShapedType::isDynamic))
    return type;
  SmallVector<int64_t> staticShape(shape);
  staticShape.front() = 2;
  return MemRefType::Builder(type).setShape(staticShape);
}

bool isContiguousMemrefType(MemRefType type) {
  auto memrefType = dyn_cast<mlir::MemRefType>(type);
  if (!memrefType)
    return false;
  if (memrefType.getLayout().isIdentity())
    return true;
  /// The result is contiguous iff `type` is for every number of rows.
  ///  A memref is contiguous iff each stride is the product of the sizes after
  ///  it. No stride depends on the size of the leading dimension, so the answer
  ///  is the same for 2 or more rows. A dimension of size 1 is the exception:
  ///  its stride is never used, so the check skips it.
  ///  Thus, we can check if the dynamic shape is contiguous if we replace the
  ///  first dim with 2
  memrefType = withStaticLeadingDim(memrefType);
  return memrefType.hasStaticShape() && memrefType.getNumElements() > 0 &&
         memref::isStaticShapeAndContiguousRowMajor(memrefType);
}

bool isStridedMultiDimMemrefType(mlir::MemRefType memRefType, int64_t &stride,
                                 int64_t &width) {
  // Extract the offset and strides from the type.
  int64_t offset;
  SmallVector<int64_t> strides;
  if (failed(memRefType.getStridesAndOffset(strides, offset)))
    return false;

  auto isStaticStrideOrOffset = [](int64_t strideOrOffset) {
    return !ShapedType::isDynamic(strideOrOffset);
  };

  // TODO: support dynamic strides; offsets could be dynamic - we only require
  // static strides (stride[1] = 1, stride[0] > size[1])
  if (!llvm::all_of(strides,
                    isStaticStrideOrOffset)) // Each stride should be static
    return false;

  int64_t rank = memRefType.getRank();
  if (rank <= 1 || strides[rank - 1] != 1) {
    return false;
  }

  // if stride of second inner dimension is greater than size of inner
  // dimension, then we have non-contiguous 2D access
  if (strides[rank - 2] > memRefType.getShape()[rank - 1]) {
    stride = strides[rank - 2];
    width = memRefType.getShape()[rank - 1];
    return true;
  }

  return false;
}

CopyToDMA classifyCopyToDMA(MemRefType sourceMemRefType,
                            MemRefType targetMemRefType) {
  int sourceMemSpace, targetMemSpace;
  // Unknown memory space - don't lower
  if (!isMemorySpaceIntTypeOrDefault(sourceMemRefType, sourceMemSpace) ||
      !isMemorySpaceIntTypeOrDefault(targetMemRefType, targetMemSpace))
    return CopyToDMA::Never;

  if (targetMemSpace == sourceMemSpace)
    return CopyToDMA::Never;

  // Two contiguous views: one 1-D DMA, whatever the sizes.
  bool sourceIsContiguous = isContiguousMemrefType(sourceMemRefType);
  bool targetIsContiguous = isContiguousMemrefType(targetMemRefType);
  if (sourceIsContiguous && targetIsContiguous)
    return CopyToDMA::Always;

  // Otherwise the DMA takes the stride of one side only. That side must be in
  // DDR, and the other side must be a contiguous view in VTCM.
  MemRefType stridedType;
  if (sourceMemSpace == DEFAULT_DDR_ADDRESS_SPACE &&
      targetMemSpace == VTCM_ADDRESS_SPACE && targetIsContiguous)
    stridedType = sourceMemRefType;
  else if (sourceMemSpace == VTCM_ADDRESS_SPACE &&
           targetMemSpace == DEFAULT_DDR_ADDRESS_SPACE && sourceIsContiguous)
    stridedType = targetMemRefType;
  else
    return CopyToDMA::Never;

  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(stridedType.getStridesAndOffset(strides, offset)))
    return CopyToDMA::Never;

  // No elements: the copy is erased, whatever the strides.
  if (llvm::is_contained(sourceMemRefType.getShape(), 0) ||
      llvm::is_contained(targetMemRefType.getShape(), 0))
    return CopyToDMA::Always;

  // A single element.
  int64_t rank = stridedType.getRank();
  if (rank == 0)
    return CopyToDMA::Always;

  // The strided view must be made of rows, in 2-D slabs if its rank is > 2.
  // HexmemCpyToDMA emits the same conditions for what is not known here.
  // Innermost stride == 1: a row is one run of memory.
  int64_t innerStride = strides[rank - 1];
  bool isKnown = ShapedType::isStatic(innerStride);
  if (isKnown && innerStride != 1)
    return CopyToDMA::Never;
  // Row stride >= row width: the rows of a slab don't overlap.
  if (rank >= 2) {
    int64_t rowStride = strides[rank - 2];
    // Both views have the same sizes: take the width from the type that has it.
    int64_t width = sourceMemRefType.getDimSize(rank - 1);
    if (ShapedType::isDynamic(width))
      width = targetMemRefType.getDimSize(rank - 1);
    if (ShapedType::isDynamic(rowStride) || ShapedType::isDynamic(width))
      isKnown = false;
    else if (rowStride < width)
      return CopyToDMA::Never;
  }
  return isKnown ? CopyToDMA::Always : CopyToDMA::RuntimeChecked;
}

void addTypeConversions(MLIRContext *context,
                        LLVMTypeConverter &typeConverter) {
  // crouton to llvm ptr
  typeConverter.addConversion([=](crouton::CroutonType type) {
    return LLVM::LLVMPointerType::get(context);
  });

  // The hexagon llvm backend does not define a separate address
  // address space for VTCM and DDR (conceptually ptr<0>, ptr<1>).
  // In our mlir flow we allocate on VTCM using runtime hexagonmem
  // calls which return memref<__, 1> that lower to ptr<1>. To be
  // compatible with llvm hexagon backend, at the last stage of
  // lowering we collapse DDR_ADDRESS_SPACE.
  typeConverter.addTypeAttributeConversion(
      [context](BaseMemRefType type, IntegerAttr vtcmAttr) {
        // Only value 1 is accepted as VTCM memory space
        if (vtcmAttr.getInt() == hexagon::VTCM_ADDRESS_SPACE) {
          return IntegerAttr::get(IntegerType::get(context, 64),
                                  hexagon::DEFAULT_DDR_ADDRESS_SPACE);
        }
        return vtcmAttr;
      });
}

} // namespace hexagon
} // namespace mlir
