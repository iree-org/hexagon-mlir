// RUN: linalg-hexagon-opt %s -split-input-file -pass-pipeline='builtin.module(func.func(hexmem-cpy-to-dma))' | FileCheck %s

// Copies whose leading dimension is dynamic become one DMA that takes the
// number of rows at run time. A copy with no rows issues no DMA and allocates
// no DMA tag.

// CHECK-LABEL: func.func @contiguous_ddr_to_vtcm
// CHECK-SAME:      %[[SRC:[a-z0-9]+]]: memref<?x2560xf16>
// CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index
// CHECK-NOT:     memref.alloc
// CHECK:         %[[ROWS:.+]] = memref.dim %[[SRC]], %[[C0]] :
// CHECK:         %[[HAS_ROWS:.+]] = arith.cmpi ne, %[[ROWS]], %[[C0]] :
// CHECK:         scf.if %[[HAS_ROWS]] {
// CHECK:           %[[TAG:.+]] = memref.alloc() : memref<1xi32>
// CHECK:           %[[WIDTH:.+]] = arith.constant 2560 : index
// CHECK:           %[[N:.+]] = arith.muli %[[ROWS]], %[[WIDTH]]
// CHECK:           memref.dma_start %[[SRC]][{{.+}}], %{{.+}}[{{.+}}], %[[N]], %[[TAG]][{{.+}}] : memref<?x2560xf16>, memref<?x2560xf16, 1>, memref<1xi32>
// CHECK:           memref.dma_wait %[[TAG]][{{.+}}], %[[N]]
// CHECK:           memref.dealloc %[[TAG]]
// CHECK:         }
// CHECK-NOT:     memref.copy
func.func @contiguous_ddr_to_vtcm(%src: memref<?x2560xf16>, %dst: memref<?x2560xf16, 1>) {
  memref.copy %src, %dst : memref<?x2560xf16> to memref<?x2560xf16, 1>
  return
}

// -----

// Rows of 2560 out of 4096 in DDR: a 2-D DMA whose height is the number of
// rows, as the lowering divides the number of elements by the width.

// CHECK-LABEL: func.func @strided_vtcm_to_ddr
// CHECK:         scf.if
// CHECK:           %[[N:.+]] = arith.muli
// CHECK-DAG:       %[[STRIDE:.+]] = arith.constant 4096 : index
// CHECK-DAG:       %[[WIDTH:.+]] = arith.constant 2560 : index
// CHECK:           memref.dma_start %{{.+}}, %[[N]], %{{.+}}[{{.+}}], %[[STRIDE]], %[[WIDTH]] : memref<?x2560xf16, 1>, memref<?x2560xf16, strided<[4096, 1], offset: ?>>, memref<1xi32>
// CHECK-NOT:     memref.copy
func.func @strided_vtcm_to_ddr(%src: memref<?x2560xf16, 1>, %dst: memref<?x2560xf16, strided<[4096, 1], offset: ?>>) {
  memref.copy %src, %dst : memref<?x2560xf16, 1> to memref<?x2560xf16, strided<[4096, 1], offset: ?>>
  return
}

// -----

// A layout with explicit strides that is contiguous for any number of rows
// becomes a 1-D DMA, without stride and width.

// CHECK-LABEL: func.func @explicit_contiguous_layout
// CHECK:         scf.if
// CHECK:           %[[N:.+]] = arith.muli
// CHECK:           memref.dma_start %{{.+}}[{{.+}}], %{{.+}}[{{.+}}], %[[N]], %{{.+}}[{{.+}}] : memref<?x2560xf16, strided<[2560, 1], offset: ?>>, memref<?x2560xf16, 1>, memref<1xi32>
// CHECK-NOT:     memref.copy
func.func @explicit_contiguous_layout(%src: memref<?x2560xf16, strided<[2560, 1], offset: ?>>, %dst: memref<?x2560xf16, 1>) {
  memref.copy %src, %dst : memref<?x2560xf16, strided<[2560, 1], offset: ?>> to memref<?x2560xf16, 1>
  return
}

// -----

// A static row count on either side is used as is.

// CHECK-LABEL: func.func @static_target_rows
// CHECK-NOT:     memref.dim
// CHECK-NOT:     scf.if
// CHECK:         %[[N:.+]] = arith.constant 327680 : index
// CHECK:         memref.dma_start %{{.+}}, %[[N]],
func.func @static_target_rows(%src: memref<?x2560xf16>, %dst: memref<128x2560xf16, 1>) {
  memref.copy %src, %dst : memref<?x2560xf16> to memref<128x2560xf16, 1>
  return
}

// -----

// A dynamic leading dimension of a rank-3 strided copy bounds the loop over
// the 2-D slabs.

// CHECK-LABEL: func.func @rank3_strided
// CHECK-SAME:      %[[SRC:[a-z0-9]+]]: memref<?x32x128xf16, strided<[8192, 256, 1], offset: ?>>
// CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index
// CHECK:         %[[ROWS:.+]] = memref.dim %[[SRC]], %[[C0]] :
// CHECK:         scf.for %{{.+}} = %{{.+}} to %[[ROWS]]
// CHECK:           memref.dma_start
func.func @rank3_strided(%src: memref<?x32x128xf16, strided<[8192, 256, 1], offset: ?>>, %dst: memref<?x32x128xf16, 1>) {
  memref.copy %src, %dst : memref<?x32x128xf16, strided<[8192, 256, 1], offset: ?>> to memref<?x32x128xf16, 1>
  return
}

// -----

// A dynamic dimension other than the leading one is not lowered.

// CHECK-LABEL: func.func @dynamic_inner_dim
// CHECK-NOT:     memref.dma_start
// CHECK:         memref.copy
func.func @dynamic_inner_dim(%src: memref<8x?xf16>, %dst: memref<8x?xf16, 1>) {
  memref.copy %src, %dst : memref<8x?xf16> to memref<8x?xf16, 1>
  return
}

// -----

// A copy with a static size of 0 issues no DMA, whether the size of 0 is the
// number of rows or an inner dimension.

// CHECK-LABEL: func.func @static_zero_rows
// CHECK-NOT:     memref.dma_start
// CHECK-NOT:     memref.copy
// CHECK:         return
func.func @static_zero_rows(%src: memref<?x2560xf16>, %dst: memref<0x2560xf16, 1>) {
  memref.copy %src, %dst : memref<?x2560xf16> to memref<0x2560xf16, 1>
  return
}

// CHECK-LABEL: func.func @static_zero_width
// CHECK-NOT:     memref.dma_start
// CHECK-NOT:     memref.copy
// CHECK:         return
func.func @static_zero_width(%src: memref<?x0xf16>, %dst: memref<?x0xf16, 1>) {
  memref.copy %src, %dst : memref<?x0xf16> to memref<?x0xf16, 1>
  return
}

// -----

// A rank-0 copy is a DMA of one element.

// CHECK-LABEL: func.func @rank0
// CHECK:         %[[N:.+]] = arith.constant 1 : index
// CHECK:         memref.dma_start %{{.+}}[], %{{.+}}[], %[[N]], %{{.+}}[{{.+}}] : memref<f16>, memref<f16, 1>, memref<1xi32>
func.func @rank0(%src: memref<f16>, %dst: memref<f16, 1>) {
  memref.copy %src, %dst : memref<f16> to memref<f16, 1>
  return
}
