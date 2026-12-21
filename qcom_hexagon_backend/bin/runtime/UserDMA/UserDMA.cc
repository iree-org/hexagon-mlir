//===- UserDMA.cc - Implementation of UserDMA API -------------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Calls to member functions are wrapped inside user-facing C style DMA APIs.
//
//===----------------------------------------------------------------------===//

#include "UserDMA.h"

#include <algorithm>

namespace hexagon {
namespace userdma {
bool inFlight(void *ptr) {
  DMADesc2D *dmaDesc = static_cast<DMADesc2D *>(ptr);
  dmpoll(); // Catch any exception occured during DMA transfer
  unsigned int done = dmaDescGetDone(dmaDesc);
  return (done != DESC_DONE_COMPLETE);
};

unsigned int UserDMA::init() { return dmpause() & DM0_STATUS_MASK; }

uint32_t UserDMA::copy(void *src, AddrSpace srcAS, void *dst, AddrSpace dstAS,
                       uint32_t numBytes, bool bypassCacheSrc,
                       bool bypassCacheDst, DMAStatus *status) {
  // A 1-D descriptor holds a length of at most 24 bits (DESC_LENGTH_MASK),
  // just under 16 MiB. Split a longer copy into chunks that fit. Each chunk is
  // a multiple of 4 KiB, so every chunk after the first starts with the same
  // alignment as the first. As in the row split of `copy2D`, the chunks are
  // linked into the descriptor chain without waiting for any of them; the
  // engine completes the chain in order, so the last chunk's token stands for
  // the whole copy. If the ring is full, `RingBuffer::alloc` blocks until its
  // oldest transfer is done.
  if (numBytes > DESC_LENGTH_MASK) {
    constexpr uint32_t kChunkBytes = DESC_LENGTH_MASK & ~0xFFFu;
    uint32_t token = 0;
    auto *srcBytes = static_cast<uint8_t *>(src);
    auto *dstBytes = static_cast<uint8_t *>(dst);
    for (uint32_t offset = 0; offset < numBytes; offset += kChunkBytes) {
      uint32_t chunkBytes = std::min(kChunkBytes, numBytes - offset);
      token = copy(srcBytes + offset, srcAS, dstBytes + offset, dstAS,
                   chunkBytes, bypassCacheSrc, bypassCacheDst, status);
      if (*status != DMASuccess)
        return 0;
    }
    return token;
  }

  // source address limited to 32 bits
  uint64_t src64 = reinterpret_cast<uint64_t>(src);
  if (!src64 || src64 > DESC_SRC_MASK) {
    *status = DMAFailure;
    return 0;
  }

  // destination address limited to 32 bits
  uint64_t dst64 = reinterpret_cast<uint64_t>(dst);
  if (!dst64 || dst64 > DESC_DST_MASK) {
    *status = DMAFailure;
    return 0;
  }

  uint32_t src32 = static_cast<uint32_t>(src64);
  uint32_t dst32 = static_cast<uint32_t>(dst64);

  // get pointer to next descriptor
  DMADesc2D *dmaDesc;
  uint32_t token;

  dmaDesc = dmaQueue->alloc(token);

  // populate descriptor fields
  dmaDescSetState(dmaDesc, DESC_STATE_READY);
  dmaDescSetDone(dmaDesc, DESC_DONE_INCOMPLETE);
  dmaDescSetNext(dmaDesc, DMA_NULL_PTR);
  dmaDescSetLength(dmaDesc, numBytes);
  dmaDescSetDescType(dmaDesc, DESC_DESCTYPE_1D);
  dmaDescSetDstComp(dmaDesc, DESC_COMP_NONE);
  dmaDescSetSrcComp(dmaDesc, DESC_COMP_NONE);

  // For now, disable bypass cache
  dmaDescSetBypassDst(dmaDesc,
                      bypassCacheDst ? DESC_BYPASS_ON : DESC_BYPASS_OFF);
  dmaDescSetBypassSrc(dmaDesc,
                      bypassCacheSrc ? DESC_BYPASS_ON : DESC_BYPASS_OFF);

  dmaDescSetOrder(dmaDesc, DESC_ORDER_NOORDER);
  dmaDescSetDone(dmaDesc, DESC_DONE_INCOMPLETE);
  dmaDescSetSrc(dmaDesc, src32);
  dmaDescSetDst(dmaDesc, dst32);

  if (isFirstDMA) {
    // `dmstart` first descriptor
    dmstart(dmaDesc);
    isFirstDMA = false;
  } else {
    // `dmlink` descriptor to tail descriptor
    dmlink(tailDMADesc, dmaDesc);
  }

  // update tail
  tailDMADesc = dmaDesc;
  *status = DMASuccess;
  return token;
}

uint32_t UserDMA::copy2D(void *src, AddrSpace srcAS, void *dst, AddrSpace dstAS,
                         uint32_t width, uint32_t height, uint32_t srcStride,
                         uint32_t dstStride, bool bypassCacheSrc,
                         bool bypassCacheDst, bool isOrdered,
                         uint32_t cacheAllocationPolicy, DMAStatus *status) {
  // The Hexagon UserDMA 2D descriptor stores ROI width/height and src/dst
  // strides in 16-bit fields (see DESC_*_MASK in UserDMADescriptors.h). If any
  // of them exceeds 0xFFFF the value is silently truncated by the dmaDescSet*
  // helpers, which corrupts the transfer (e.g. only the first row lands at the
  // right address). So the copy is split, with the addresses of the parts
  // computed in full-width host arithmetic:
  // - If only the height is too large, into blocks of at most 0xFFFF rows, one
  //   2D descriptor each.
  // - Otherwise into one 1D transfer per row; `copy` splits a row that is
  //   too long for one 1D descriptor.
  // The parts are linked into the descriptor chain without waiting for any of
  // them; the engine completes the chain in order, so the last part's token
  // stands for the whole copy. If the ring is full, `RingBuffer::alloc` blocks
  // until its oldest transfer is done.
  constexpr uint32_t kDesc2DFieldMax = 0xFFFF;
  auto *srcBytes = static_cast<uint8_t *>(src);
  auto *dstBytes = static_cast<uint8_t *>(dst);
  bool rowFits = width <= kDesc2DFieldMax && srcStride <= kDesc2DFieldMax &&
                 dstStride <= kDesc2DFieldMax;
  if (rowFits && height > kDesc2DFieldMax) {
    uint32_t token = 0;
    for (uint64_t row = 0; row < height; row += kDesc2DFieldMax) {
      uint32_t rows = std::min<uint64_t>(kDesc2DFieldMax, height - row);
      token =
          copy2D(srcBytes + row * srcStride, srcAS, dstBytes + row * dstStride,
                 dstAS, width, rows, srcStride, dstStride, bypassCacheSrc,
                 bypassCacheDst, isOrdered, cacheAllocationPolicy, status);
      if (*status != DMASuccess)
        return 0;
    }
    return token;
  }
  if (!rowFits) {
    uint32_t token = 0;
    for (uint32_t row = 0; row < height; ++row) {
      DMAStatus rowStatus = DMAFailure;
      token = copy(srcBytes + static_cast<uint64_t>(row) * srcStride, srcAS,
                   dstBytes + static_cast<uint64_t>(row) * dstStride, dstAS,
                   width, bypassCacheSrc, bypassCacheDst, &rowStatus);
      if (rowStatus != DMASuccess) {
        *status = rowStatus;
        return 0;
      }
    }
    *status = DMASuccess;
    return token;
  }
  *status = DMAFailure;
  // source address limited to 32 bits
  uint64_t src64 = reinterpret_cast<uint64_t>(src);
  if (!src64 || src64 > DESC_SRC_MASK) {
    return 0;
  }

  // destination address limited to 32 bits
  uint64_t dst64 = reinterpret_cast<uint64_t>(dst);
  if (!dst64 || dst64 > DESC_DST_MASK) {
    return 0;
  }

  uint32_t src32 = static_cast<uint32_t>(src64);
  uint32_t dst32 = static_cast<uint32_t>(dst64);

  // get pointer to next descriptor
  DMADesc2D *dmaDesc;
  uint32_t token;

  dmaDesc = dmaQueue->alloc(token);
  // This transfer is not ordered wrt earlier transfers;
  // DMA Done bit cleared; No read/write cache allocation policy
  std::memset(dmaDesc, 0, sizeof(DMADesc2D));

  // populate descriptor fields
  dmaDescSetState(dmaDesc, DESC_STATE_READY);
  dmaDescSetDone(dmaDesc, DESC_DONE_INCOMPLETE);
  dmaDescSetNext(dmaDesc, DMA_NULL_PTR);
  dmaDescSetDescType(dmaDesc, DESC_DESCTYPE_2D);
  dmaDescSetDstComp(dmaDesc, DESC_COMP_NONE);
  dmaDescSetSrcComp(dmaDesc, DESC_COMP_NONE);

  dmaDescSetROIWidth(dmaDesc, width);
  dmaDescSetROIHeight(dmaDesc, height);
  dmaDescSetSrcStride(dmaDesc, srcStride);
  dmaDescSetDstStride(dmaDesc, dstStride);

  dmaDescSetBypassDst(dmaDesc,
                      bypassCacheDst ? DESC_BYPASS_ON : DESC_BYPASS_OFF);
  dmaDescSetBypassSrc(dmaDesc,
                      bypassCacheSrc ? DESC_BYPASS_ON : DESC_BYPASS_OFF);

  dmaDescSetOrder(dmaDesc, DESC_ORDER_NOORDER);
  dmaDescSetDone(dmaDesc, DESC_DONE_INCOMPLETE);
  dmaDescSetSrc(dmaDesc, src32);
  dmaDescSetDst(dmaDesc, dst32);

  // On first call use dmstart instruction and reset isFirstDMA flag.
  // On subsequent calls use dmlink instruction, linking previous(tailDMADesc)
  // to current.
  if (isFirstDMA) {
    // `dmstart` first descriptor
    dmstart(dmaDesc);
    isFirstDMA = false;
  } else {
    // `dmlink` descriptor to tail descriptor
    dmlink(tailDMADesc, dmaDesc);
  }

  // update tail
  tailDMADesc = dmaDesc;
  *status = DMASuccess;
  return token;
}

void UserDMA::wait(uint32_t token) {
  DMADesc2D *dmaDesc = dmaQueue->getDataPtr(token);
  assert(dmaDesc != nullptr);
  while (inFlight(dmaDesc))
    ; // keep looping till DMA transfer is in progress
}

UserDMA::UserDMA(int fifoLen) : ownerThread(qurt_thread_get_id()) {
  // reset DMA engine
  unsigned int status = init();
  assert(status == DM0_STATUS_IDLE);

  dmaQueue = new RingBuffer<DMADesc2D>(fifoLen, inFlight);
}

UserDMA::~UserDMA() {
  // Stop the DMA engine. When destroyed from another thread (module unload),
  // `init` would pause the calling thread's engine instead, so skip it.
  if (qurt_thread_get_id() == ownerThread)
    init();
  delete dmaQueue;
}
} // namespace userdma
} // namespace hexagon
