// RUN: linalg-hexagon-opt %s -hexagonmem-to-llvm 2>&1 | FileCheck %s

// A layout with explicit strides is contiguous if it is for any number of rows.
// The copy takes its size from the descriptor at run time.

// CHECK-NOT:   warning
// CHECK-LABEL: func.func @contiguous_rows
// CHECK:         llvm.call @hexagon_runtime_copy_dsp({{.*}}) : (!llvm.ptr, !llvm.ptr, i32, i1, i1) -> ()
// CHECK-NOT:     memrefCopy
func.func @contiguous_rows(%src: memref<?x64xf16, strided<[64, 1], offset: ?>>, %dst: memref<?x64xf16, strided<[64, 1], offset: ?>, 1>) {
  hexagonmem.copy %src, %dst : memref<?x64xf16, strided<[64, 1], offset: ?>> to memref<?x64xf16, strided<[64, 1], offset: ?>, 1>
  return
}
