//===- Common.h   - some useful common definitions types and functions ----===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//

#ifndef HEXAGON_COMMON_COMMON_H
#define HEXAGON_COMMON_COMMON_H
#include <memory>
#include <optional>

#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
namespace mlir {
namespace hexagon {

inline constexpr unsigned DEFAULT_DDR_ADDRESS_SPACE = 0;
inline constexpr unsigned VTCM_ADDRESS_SPACE = 1;

inline const SmallVector<unsigned> INT8_CROUTON_SHAPE = {8, 8, 32};
inline const SmallVector<unsigned> F16_CROUTON_SHAPE = {8, 2, 32, 2};

/// Return `true` if memref type either doesn't have any memspace attribute
/// (in which case it belongs to default DDR memspace 0) or has an integer
/// attribute. If so, it updates memSpaceID with the attribute's value.
bool isMemorySpaceIntTypeOrDefault(mlir::MemRefType type, int &memSpaceID);

/// Return `true` if memref address-space is VTCM.
bool isInVTCMAddressSpace(MemRefType type);

/// Return `true` if memref type is contiguous.
/// A memref that does not give its strides always is.
/// For one that gives them, the shape must be static to tell,
/// except for the leading dimension: if only that one is dynamic,
/// the type counts as contiguous if it is for every number of rows.
bool isContiguousMemrefType(MemRefType type);

/// Return `true` if memref type is a strided multi-dim memref type. If so,
/// set the arguments' values to the memref type's stride and width.
bool isStridedMultiDimMemrefType(mlir::MemRefType memRefType, int64_t &stride,
                                 int64_t &width);

/// What HexmemCpyToDMA does with a copy, as far as the types tell.
enum class CopyToDMA {
  /// It stays a copy.
  Never,
  /// Whether it is a DMA or stays a copy is checked at run time.
  RuntimeChecked,
  /// It becomes a DMA, without a copy as fallback. If it has no elements, it is
  /// erased, or skipped at run time.
  Always,
};

/// Classifies a copy between these views. The DMA needs either two contiguous
/// views, or a contiguous view in VTCM and a view in DDR made of rows: the
/// innermost stride is 1 and the rows don't overlap. Sizes and strides may be
/// dynamic. The result is RuntimeChecked if they leave open whether the DDR
/// view is made of rows.
CopyToDMA classifyCopyToDMA(MemRefType source, MemRefType target);

// LLVM ptr type conversion to support llvm hexagon backend.
void addTypeConversions(MLIRContext *context, LLVMTypeConverter &typeConverter);

template <typename T>
std::string toString(SmallVector<T> vec, std::string delim = ",") {
  std::stringstream msg;
  for (auto s : vec)
    msg << s << delim;
  return msg.str();
}

static bool isEnvTrue(const char *name) {
  if (const char *env = std::getenv(name)) {
    std::string envStr(env);
    std::transform(envStr.begin(), envStr.end(), envStr.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return envStr == "on" || envStr == "true" || envStr == "1";
  }
  return false;
}

} // namespace hexagon
} // namespace mlir

#endif // HEXAGON_COMMON_COMMON_H
