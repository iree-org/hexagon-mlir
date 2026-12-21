// RUN: linalg-hexagon-opt %s -split-input-file -pass-pipeline='builtin.module(func.func(hexmem-cpy-to-dma))' | FileCheck %s

// Copies with dynamic sizes or strides become DMAs that take them at run time.
// A copy with no elements issues no DMA and allocates no DMA tag. That check
// comes first: an empty copy needs neither the row check nor the fallback.

// CHECK-LABEL: func.func @contiguous_ddr_to_vtcm
// CHECK-SAME:      %[[SRC:[a-z0-9]+]]: memref<?x2560xf16>
// CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index
// CHECK-NOT:     memref.alloc
// CHECK:         %[[ROWS:.+]] = memref.dim %[[SRC]], %[[C0]] :
// CHECK:         %[[HAS_ROWS:.+]] = arith.cmpi ne, %[[ROWS]], %[[C0]] :
// CHECK:         %[[WIDTH:.+]] = arith.constant 2560 : index
// CHECK:         scf.if %[[HAS_ROWS]] {
// CHECK:           %[[TAG:.+]] = memref.alloc() : memref<1xi32>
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
// CHECK-NOT:     arith.cmpi eq
// CHECK-NOT:     arith.cmpi sge
// CHECK-DAG:     %[[STRIDE:.+]] = arith.constant 4096 : index
// CHECK-DAG:     %[[WIDTH:.+]] = arith.constant 2560 : index
// CHECK:         scf.if
// CHECK:           %[[N:.+]] = arith.muli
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

// Two contiguous views may have any dynamic dimension: the number of elements
// is read at run time.

// CHECK-LABEL: func.func @dynamic_inner_dim
// CHECK-SAME:      %[[SRC:[a-z0-9]+]]: memref<8x?xf16>
// CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG:     arith.constant 8 : index
// CHECK:         %[[WIDTH:.+]] = memref.dim %[[SRC]], %{{.+}} :
// CHECK:         %[[HAS:.+]] = arith.cmpi ne, %[[WIDTH]], %[[C0]] :
// CHECK:         scf.if %[[HAS]] {
// CHECK:           %[[N:.+]] = arith.muli %[[WIDTH]], %{{.+}}
// CHECK:           memref.dma_start %{{.+}}[{{.+}}], %{{.+}}[{{.+}}], %[[N]], %{{.+}}[{{.+}}] : memref<8x?xf16>, memref<8x?xf16, 1>, memref<1xi32>
// CHECK-NOT:     memref.copy
func.func @dynamic_inner_dim(%src: memref<8x?xf16>, %dst: memref<8x?xf16, 1>) {
  memref.copy %src, %dst : memref<8x?xf16> to memref<8x?xf16, 1>
  return
}

// -----

// A rank-3 view that is not contiguous may have any dynamic dimension: each
// 2-D slab is a DMA whose number of rows is read at run time. With static
// strides and width, nothing is left to check at run time.

// CHECK-LABEL: func.func @rank3_strided_dynamic_inner_dim
// CHECK-SAME:      %[[SRC:[a-z0-9]+]]: memref<4x?x128xf16, strided<[8192, 256, 1], offset: ?>>
// CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG:     %[[SLABS:.+]] = arith.constant 4 : index
// CHECK:         %[[ROWS:.+]] = memref.dim %[[SRC]], %{{.+}} :
// CHECK:         %[[HAS:.+]] = arith.cmpi ne, %[[ROWS]], %[[C0]] :
// CHECK-DAG:     %[[WIDTH:.+]] = arith.constant 128 : index
// CHECK-DAG:     %[[STRIDE:.+]] = arith.constant 256 : index
// CHECK-NOT:     arith.cmpi
// CHECK:         scf.if %[[HAS]] {
// CHECK:           %[[TAG:.+]] = memref.alloc() : memref<1xi32>
// CHECK:           scf.for %[[I:.+]] = %[[C0]] to %[[SLABS]]
// CHECK:             %[[SLAB:.+]] = memref.subview %[[SRC]][%[[I]], 0, 0] [1, %[[ROWS]], 128] [1, 1, 1]
// CHECK:             %[[N:.+]] = arith.muli %[[ROWS]], %[[WIDTH]]
// CHECK:             memref.dma_start %[[SLAB]][%[[C0]], %[[C0]], %[[C0]]], %{{.+}}[%[[I]], %[[C0]], %[[C0]]], %[[N]], %[[TAG]][%[[C0]]], %[[STRIDE]], %[[WIDTH]] :
// CHECK:             memref.dma_wait %[[TAG]][%[[C0]]], %[[N]]
// CHECK:           }
// CHECK:           memref.dealloc %[[TAG]]
// CHECK-NOT:     memref.copy
func.func @rank3_strided_dynamic_inner_dim(%src: memref<4x?x128xf16, strided<[8192, 256, 1], offset: ?>>, %dst: memref<4x?x128xf16, 1>) {
  memref.copy %src, %dst : memref<4x?x128xf16, strided<[8192, 256, 1], offset: ?>> to memref<4x?x128xf16, 1>
  return
}

// -----

// A view in DDR with dynamic strides: the DMA takes the row stride and width at
// run time. Whether the elements of a row are next to each other, and whether
// rows don't overlap, is checked at run time. If not, the original copy runs.

// CHECK-LABEL: func.func @dynamic_strides
// CHECK-SAME:      %[[SRC:[a-z0-9]+]]: memref<?x?xf16, strided<[?, ?], offset: ?>>
// CHECK-SAME:      %[[DST:[a-z0-9]+]]: memref<?x?xf16, 1>
// CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG:     %[[C1:.+]] = arith.constant 1 : index
// CHECK:         %[[H:.+]] = memref.dim %[[SRC]], %[[C0]] :
// CHECK:         %[[H_NZ:.+]] = arith.cmpi ne, %[[H]], %[[C0]] :
// CHECK:         %[[W:.+]] = memref.dim %[[SRC]], %{{.+}} :
// CHECK:         %[[W_NZ:.+]] = arith.cmpi ne, %[[W]], %[[C0]] :
// CHECK:         %[[HAS:.+]] = arith.andi %[[H_NZ]], %[[W_NZ]] :
// CHECK:         %{{.+}}, %{{.+}}, %{{.+}}:2, %[[STRIDES:[a-z_0-9]+]]:2 = memref.extract_strided_metadata %[[SRC]]
// CHECK:         %[[INNER:.+]] = arith.cmpi eq, %[[STRIDES]]#1, %[[C1]] :
// CHECK:         %[[APART:.+]] = arith.cmpi sge, %[[STRIDES]]#0, %[[W]] :
// CHECK:         %[[IS_ROWS:.+]] = arith.andi %[[INNER]], %[[APART]] :
// CHECK:         scf.if %[[HAS]] {
// CHECK:           scf.if %[[IS_ROWS]] {
// CHECK:             %[[TAG:.+]] = memref.alloc() : memref<1xi32>
// CHECK:             %[[N:.+]] = arith.muli %[[H]], %[[W]]
// CHECK:             memref.dma_start %[[SRC]][{{.+}}], %[[DST]][{{.+}}], %[[N]], %[[TAG]][{{.+}}], %[[STRIDES]]#0, %[[W]] :
// CHECK:             memref.dma_wait
// CHECK:             memref.dealloc %[[TAG]]
// CHECK:           } else {
// CHECK-NEXT:        memref.copy %[[SRC]], %[[DST]]
// CHECK-NEXT:      }
// CHECK-NEXT:    }
func.func @dynamic_strides(%src: memref<?x?xf16, strided<[?, ?], offset: ?>>, %dst: memref<?x?xf16, 1>) {
  memref.copy %src, %dst : memref<?x?xf16, strided<[?, ?], offset: ?>> to memref<?x?xf16, 1>
  return
}

// -----

// An innermost stride of 1 needs no check for it. A dynamic row stride is still
// checked against the width. A view in DDR may also be the target.

// CHECK-LABEL: func.func @dynamic_row_stride_vtcm_to_ddr
// CHECK-NOT:     arith.cmpi eq
// CHECK:         %[[APART:.+]] = arith.cmpi sge, %{{.+}}, %{{.+}} :
// CHECK:         scf.if %[[APART]] {
// CHECK:           memref.dma_start %{{.+}}, %{{.+}}, %{{.+}}[{{.+}}], %{{.+}}, %{{.+}} : memref<?x64xf16, 1>, memref<?x64xf16, strided<[?, 1], offset: ?>>, memref<1xi32>
// CHECK:         } else {
// CHECK-NEXT:      memref.copy
func.func @dynamic_row_stride_vtcm_to_ddr(%src: memref<?x64xf16, 1>, %dst: memref<?x64xf16, strided<[?, 1], offset: ?>>) {
  memref.copy %src, %dst : memref<?x64xf16, 1> to memref<?x64xf16, strided<[?, 1], offset: ?>>
  return
}

// -----

// A rank-1 view with a dynamic stride is contiguous if the stride is 1: a 1-D
// DMA, without stride and width.

// CHECK-LABEL: func.func @rank1_dynamic_stride
// CHECK:         %[[IS_UNIT:.+]] = arith.cmpi eq,
// CHECK:         scf.if %[[IS_UNIT]] {
// CHECK:           memref.dma_start %{{.+}}[{{.+}}], %{{.+}}[{{.+}}], %{{.+}}, %{{.+}}[{{.+}}] : memref<?xf16, strided<[?], offset: ?>>, memref<?xf16, 1>, memref<1xi32>
// CHECK:         } else {
// CHECK-NEXT:      memref.copy
func.func @rank1_dynamic_stride(%src: memref<?xf16, strided<[?], offset: ?>>, %dst: memref<?xf16, 1>) {
  memref.copy %src, %dst : memref<?xf16, strided<[?], offset: ?>> to memref<?xf16, 1>
  return
}

// -----

// A hexagonmem.copy keeps a hexagonmem.copy for the run-time fallback.

// CHECK-LABEL: func.func @hexagonmem_dynamic_strides
// CHECK:         scf.if
// CHECK:           memref.dma_start
// CHECK:         } else {
// CHECK-NEXT:      hexagonmem.copy
func.func @hexagonmem_dynamic_strides(%src: memref<?x?xf16, strided<[?, ?], offset: ?>>, %dst: memref<?x?xf16, 1>) {
  hexagonmem.copy %src, %dst : memref<?x?xf16, strided<[?, ?], offset: ?>> to memref<?x?xf16, 1>
  return
}

// -----

// A rank-3 view with dynamic strides: the slab loop runs inside the run-time
// checks, with the row stride of each slab read from the view.

// CHECK-LABEL: func.func @rank3_dynamic_strides
// CHECK-SAME:      %[[SRC:[a-z0-9]+]]: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>
// CHECK:         %[[SLABS:.+]] = memref.dim %[[SRC]], %{{.+}} :
// CHECK:         %[[ROWS:.+]] = memref.dim %[[SRC]], %{{.+}} :
// CHECK:         %[[W:.+]] = memref.dim %[[SRC]], %{{.+}} :
// CHECK:         %[[HAS:.+]] = arith.andi
// CHECK:         %{{.+}}, %{{.+}}, %{{.+}}:3, %[[STRIDES:[a-z_0-9]+]]:3 = memref.extract_strided_metadata %[[SRC]]
// CHECK:         %[[INNER:.+]] = arith.cmpi eq, %[[STRIDES]]#2,
// CHECK:         %[[APART:.+]] = arith.cmpi sge, %[[STRIDES]]#1, %[[W]] :
// CHECK:         %[[IS_ROWS:.+]] = arith.andi %[[INNER]], %[[APART]] :
// CHECK:         scf.if %[[HAS]] {
// CHECK:           scf.if %[[IS_ROWS]] {
// CHECK:             scf.for %[[I:.+]] = %{{.+}} to %[[SLABS]]
// CHECK:               %[[SLAB:.+]] = memref.subview %[[SRC]][%[[I]], 0, 0] [1, %[[ROWS]], %[[W]]] [1, 1, 1]
// CHECK:               %[[N:.+]] = arith.muli %[[ROWS]], %[[W]]
// CHECK:               memref.dma_start %[[SLAB]][{{.+}}], %{{.+}}[%[[I]], {{.+}}], %[[N]], %{{.+}}[{{.+}}], %[[STRIDES]]#1, %[[W]] :
// CHECK:           } else {
// CHECK-NEXT:        memref.copy
// CHECK-NEXT:      }
// CHECK-NEXT:    }
func.func @rank3_dynamic_strides(%src: memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>>, %dst: memref<?x?x?xf16, 1>) {
  memref.copy %src, %dst : memref<?x?x?xf16, strided<[?, ?, ?], offset: ?>> to memref<?x?x?xf16, 1>
  return
}

// -----

// A rank-4 view in DDR as the target: a loop nest over the two outer
// dimensions, with a dynamic bound read at run time.

// CHECK-LABEL: func.func @rank4_vtcm_to_ddr
// CHECK-SAME:      %[[SRC:[a-z0-9]+]]: memref<2x?x8x64xf16, 1>
// CHECK-SAME:      %[[DST:[a-z0-9]+]]: memref<2x?x8x64xf16, strided<[?, 1024, 128, 1], offset: ?>>
// CHECK-NOT:     arith.cmpi eq
// CHECK-NOT:     arith.cmpi sge
// CHECK:         scf.if
// CHECK:           scf.for %[[I:[a-z0-9]+]] =
// CHECK:             scf.for %[[J:[a-z0-9]+]] = %{{.+}} to %{{.+}}
// CHECK:               %[[SLAB:.+]] = memref.subview %[[DST]][%[[I]], %[[J]], 0, 0] [1, 1, 8, 64] [1, 1, 1, 1]
// CHECK:               memref.dma_start %[[SRC]][%[[I]], %[[J]], {{.+}}], %[[SLAB]][{{.+}}], %{{.+}}, %{{.+}}[{{.+}}], %{{.+}}, %{{.+}} : memref<2x?x8x64xf16, 1>, memref<1x1x8x64xf16
// CHECK-NOT:     memref.copy
func.func @rank4_vtcm_to_ddr(%src: memref<2x?x8x64xf16, 1>, %dst: memref<2x?x8x64xf16, strided<[?, 1024, 128, 1], offset: ?>>) {
  memref.copy %src, %dst : memref<2x?x8x64xf16, 1> to memref<2x?x8x64xf16, strided<[?, 1024, 128, 1], offset: ?>>
  return
}

// -----

// A static innermost stride other than 1, or rows that overlap, are not
// lowered.

// CHECK-LABEL: func.func @static_inner_stride_2
// CHECK-NOT:     memref.dma_start
// CHECK:         memref.copy
func.func @static_inner_stride_2(%src: memref<?x64xf16, strided<[256, 2], offset: ?>>, %dst: memref<?x64xf16, 1>) {
  memref.copy %src, %dst : memref<?x64xf16, strided<[256, 2], offset: ?>> to memref<?x64xf16, 1>
  return
}

// CHECK-LABEL: func.func @overlapping_rows
// CHECK-NOT:     memref.dma_start
// CHECK:         memref.copy
func.func @overlapping_rows(%src: memref<8x64xf16, strided<[32, 1], offset: ?>>, %dst: memref<8x64xf16, 1>) {
  memref.copy %src, %dst : memref<8x64xf16, strided<[32, 1], offset: ?>> to memref<8x64xf16, 1>
  return
}

// CHECK-LABEL: func.func @rank3_overlapping_rows
// CHECK-NOT:     memref.dma_start
// CHECK:         memref.copy
func.func @rank3_overlapping_rows(%src: memref<?x8x64xf16, strided<[?, 32, 1], offset: ?>>, %dst: memref<?x8x64xf16, 1>) {
  memref.copy %src, %dst : memref<?x8x64xf16, strided<[?, 32, 1], offset: ?>> to memref<?x8x64xf16, 1>
  return
}

// -----

// With a dynamic size and rows that are never rows, the copy is kept as is: no
// run-time check and none of the ops built for the checks are left.

// CHECK-LABEL: func.func @dynamic_size_never_rows
// CHECK-NEXT:    arith.constant 0 : index
// CHECK-NEXT:    arith.constant 1 : index
// CHECK-NEXT:    memref.copy
// CHECK-NEXT:    return
func.func @dynamic_size_never_rows(%src: memref<?x64xf16, strided<[256, 2], offset: ?>>, %dst: memref<?x64xf16, 1>) {
  memref.copy %src, %dst : memref<?x64xf16, strided<[256, 2], offset: ?>> to memref<?x64xf16, 1>
  return
}

// -----

// An empty copy is erased even if its view is never rows: the size check comes
// first.

// CHECK-LABEL: func.func @empty_never_rows
// CHECK-NOT:     memref.copy
// CHECK-NOT:     memref.dma_start
func.func @empty_never_rows(%src: memref<0x64xf16, strided<[256, 2], offset: ?>>, %dst: memref<0x64xf16, 1>) {
  memref.copy %src, %dst : memref<0x64xf16, strided<[256, 2], offset: ?>> to memref<0x64xf16, 1>
  return
}

// -----

// A view in VTCM must be contiguous: the DMA takes only one stride.

// CHECK-LABEL: func.func @strided_vtcm
// CHECK-NOT:     memref.dma_start
// CHECK:         memref.copy
func.func @strided_vtcm(%src: memref<?x64xf16>, %dst: memref<?x64xf16, strided<[?, 1], offset: ?>, 1>) {
  memref.copy %src, %dst : memref<?x64xf16> to memref<?x64xf16, strided<[?, 1], offset: ?>, 1>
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
// CHECK:         memref.alloc
// CHECK:         %[[N:.+]] = arith.constant 1 : index
// CHECK:         memref.dma_start %{{.+}}[], %{{.+}}[], %[[N]], %{{.+}}[{{.+}}] : memref<f16>, memref<f16, 1>, memref<1xi32>
func.func @rank0(%src: memref<f16>, %dst: memref<f16, 1>) {
  memref.copy %src, %dst : memref<f16> to memref<f16, 1>
  return
}
