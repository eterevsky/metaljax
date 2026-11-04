// The ragged DECODE form (execute_test.py `_ragged_decode_forms` D1: one MoE
// layer stack, bf16, decode T = 1, top-k 2 of g = 8, three lax.ragged_dot in
// a lax.scan over transposed [g, L, k, n] stacks) exactly as jax 0.11.2
// lowers it (jax.jit(...).lower(...).as_text(); module renamed from
// @jit_rgd_d1).  Its interval starts are jax <= 0.11's spelling,
// `concatenate([0], ends[:-1])`; ragged_decode_subtract_starts.mlir is the
// same program from jax 0.12.0.1 and differs ONLY in that spelling.  Kept so
// metal_ragged.cc's MatchStarts stays tested on both spellings now that the
// venv runs jax 0.12 (exported artifacts and older jax still emit this one).
module @jit_rgx_concat attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<1x1x32xbf16>, %arg1: tensor<3x32x8xbf16>, %arg2: tensor<8x3x32x16xbf16>, %arg3: tensor<8x3x32x16xbf16>, %arg4: tensor<8x3x16x32xbf16>, %arg5: tensor<3x32x16xbf16>, %arg6: tensor<3x32x16xbf16>, %arg7: tensor<3x16x32xbf16>) -> (tensor<1x1x32xbf16> {jax.result_info = "result[0]"}, tensor<3x2x32xbf16> {jax.result_info = "result[1][0]"}, tensor<3x1x32xbf16> {jax.result_info = "result[1][1]"}) {
    %0 = stablehlo.transpose %arg2, dims = [1, 0, 2, 3] : (tensor<8x3x32x16xbf16>) -> tensor<3x8x32x16xbf16>
    %1 = stablehlo.transpose %arg3, dims = [1, 0, 2, 3] : (tensor<8x3x32x16xbf16>) -> tensor<3x8x32x16xbf16>
    %2 = stablehlo.transpose %arg4, dims = [1, 0, 2, 3] : (tensor<8x3x16x32xbf16>) -> tensor<3x8x16x32xbf16>
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %3 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<bf16>) -> tensor<3x2x32xbf16>
    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %4 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<bf16>) -> tensor<3x1x32xbf16>
    %c = stablehlo.constant dense<0> : tensor<i32>
    %5:11 = stablehlo.while(%iterArg = %arg1, %iterArg_1 = %0, %iterArg_2 = %1, %iterArg_3 = %2, %iterArg_4 = %arg5, %iterArg_5 = %arg6, %iterArg_6 = %arg7, %iterArg_7 = %c, %iterArg_8 = %arg0, %iterArg_9 = %3, %iterArg_10 = %4) : tensor<3x32x8xbf16>, tensor<3x8x32x16xbf16>, tensor<3x8x32x16xbf16>, tensor<3x8x16x32xbf16>, tensor<3x32x16xbf16>, tensor<3x32x16xbf16>, tensor<3x16x32xbf16>, tensor<i32>, tensor<1x1x32xbf16>, tensor<3x2x32xbf16>, tensor<3x1x32xbf16>
    cond {
      %c_11 = stablehlo.constant dense<3> : tensor<i32>
      %6 = stablehlo.compare LT, %iterArg_7, %c_11, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %6 : tensor<i1>
    } do {
      %6 = func.call @dynamic_index_in_dim(%iterArg, %iterArg_7) : (tensor<3x32x8xbf16>, tensor<i32>) -> tensor<32x8xbf16>
      %7 = func.call @dynamic_index_in_dim_0(%iterArg_1, %iterArg_7) : (tensor<3x8x32x16xbf16>, tensor<i32>) -> tensor<8x32x16xbf16>
      %8 = func.call @dynamic_index_in_dim_0(%iterArg_2, %iterArg_7) : (tensor<3x8x32x16xbf16>, tensor<i32>) -> tensor<8x32x16xbf16>
      %9 = func.call @dynamic_index_in_dim_1(%iterArg_3, %iterArg_7) : (tensor<3x8x16x32xbf16>, tensor<i32>) -> tensor<8x16x32xbf16>
      %10 = func.call @dynamic_index_in_dim_2(%iterArg_4, %iterArg_7) : (tensor<3x32x16xbf16>, tensor<i32>) -> tensor<32x16xbf16>
      %11 = func.call @dynamic_index_in_dim_2(%iterArg_5, %iterArg_7) : (tensor<3x32x16xbf16>, tensor<i32>) -> tensor<32x16xbf16>
      %12 = func.call @dynamic_index_in_dim_3(%iterArg_6, %iterArg_7) : (tensor<3x16x32xbf16>, tensor<i32>) -> tensor<16x32xbf16>
      %13 = stablehlo.reshape %iterArg_8 : (tensor<1x1x32xbf16>) -> tensor<1x32xbf16>
      %14 = stablehlo.dot_general %13, %6, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<1x32xbf16>, tensor<32x8xbf16>) -> tensor<1x8xbf16>
      %15 = stablehlo.convert %14 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
      %cst_11 = stablehlo.constant dense<0xFF800000> : tensor<f32>
      %16 = stablehlo.reduce(%15 init: %cst_11) applies stablehlo.maximum across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
      %cst_12 = stablehlo.constant dense<0xFF800000> : tensor<f32>
      %17 = stablehlo.broadcast_in_dim %cst_12, dims = [] : (tensor<f32>) -> tensor<1xf32>
      %18 = stablehlo.maximum %17, %16 : tensor<1xf32>
      %19 = stablehlo.broadcast_in_dim %18, dims = [0] : (tensor<1xf32>) -> tensor<1x1xf32>
      %20 = stablehlo.broadcast_in_dim %19, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
      %21 = stablehlo.subtract %15, %20 : tensor<1x8xf32>
      %22 = stablehlo.exponential %21 : tensor<1x8xf32>
      %cst_13 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
      %23 = stablehlo.reduce(%22 init: %cst_13) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
      %24 = stablehlo.broadcast_in_dim %23, dims = [0] : (tensor<1xf32>) -> tensor<1x1xf32>
      %25 = stablehlo.broadcast_in_dim %24, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
      %26 = stablehlo.divide %22, %25 : tensor<1x8xf32>
      %values, %indices = chlo.top_k(%26, k = 2) : tensor<1x8xf32> -> (tensor<1x2xf32>, tensor<1x2xi32>)
      %27 = stablehlo.reshape %indices : (tensor<1x2xi32>) -> tensor<2xi32>
      %28 = func.call @argsort(%27) : (tensor<2xi32>) -> tensor<2xi32>
      %29 = stablehlo.broadcast_in_dim %13, dims = [0, 2] : (tensor<1x32xbf16>) -> tensor<1x2x32xbf16>
      %30 = stablehlo.reshape %29 : (tensor<1x2x32xbf16>) -> tensor<2x32xbf16>
      %c_14 = stablehlo.constant dense<0> : tensor<i32>
      %31 = stablehlo.broadcast_in_dim %c_14, dims = [] : (tensor<i32>) -> tensor<2xi32>
      %32 = stablehlo.compare LT, %28, %31, SIGNED : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi1>
      %c_15 = stablehlo.constant dense<2> : tensor<i32>
      %33 = stablehlo.broadcast_in_dim %c_15, dims = [] : (tensor<i32>) -> tensor<2xi32>
      %34 = stablehlo.add %28, %33 : tensor<2xi32>
      %35 = stablehlo.select %32, %34, %28 : tensor<2xi1>, tensor<2xi32>
      %36 = stablehlo.broadcast_in_dim %35, dims = [0] : (tensor<2xi32>) -> tensor<2x1xi32>
      %37 = "stablehlo.gather"(%30, %36) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 32>}> : (tensor<2x32xbf16>, tensor<2x1xi32>) -> tensor<2x32xbf16>
      %c_16 = stablehlo.constant dense<0> : tensor<i32>
      %38 = stablehlo.broadcast_in_dim %c_16, dims = [] : (tensor<i32>) -> tensor<8xi32>
      %c_17 = stablehlo.constant dense<0> : tensor<i32>
      %39 = func.call @clip(%27, %c_17) : (tensor<2xi32>, tensor<i32>) -> tensor<2xi32>
      %c_18 = stablehlo.constant dense<0> : tensor<i32>
      %40 = stablehlo.broadcast_in_dim %c_18, dims = [] : (tensor<i32>) -> tensor<2xi32>
      %41 = stablehlo.compare LT, %39, %40, SIGNED : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi1>
      %c_19 = stablehlo.constant dense<8> : tensor<i32>
      %42 = stablehlo.broadcast_in_dim %c_19, dims = [] : (tensor<i32>) -> tensor<2xi32>
      %43 = stablehlo.add %39, %42 : tensor<2xi32>
      %44 = stablehlo.select %41, %43, %39 : tensor<2xi1>, tensor<2xi32>
      %45 = stablehlo.broadcast_in_dim %44, dims = [0] : (tensor<2xi32>) -> tensor<2x1xi32>
      %c_20 = stablehlo.constant dense<1> : tensor<i32>
      %46 = stablehlo.broadcast_in_dim %c_20, dims = [] : (tensor<i32>) -> tensor<2xi32>
      %47 = "stablehlo.scatter"(%38, %45, %46) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}> ({
      ^bb0(%arg8: tensor<i32>, %arg9: tensor<i32>):
        %141 = stablehlo.add %arg8, %arg9 : tensor<i32>
        stablehlo.return %141 : tensor<i32>
      }) : (tensor<8xi32>, tensor<2x1xi32>, tensor<2xi32>) -> tensor<8xi32>
      %cst_21 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
      %48 = stablehlo.pad %37, %cst_21, low = [0, 0], high = [14, 0], interior = [0, 0] : (tensor<2x32xbf16>, tensor<bf16>) -> tensor<16x32xbf16>
      %49 = stablehlo.broadcast_in_dim %48, dims = [1, 2] : (tensor<16x32xbf16>) -> tensor<8x16x32xbf16>
      %50 = stablehlo.iota dim = 1 : tensor<8x16x32xi32>
      %51 = func.call @cumsum(%47) : (tensor<8xi32>) -> tensor<8xi32>
      %c_22 = stablehlo.constant dense<0> : tensor<i32>
      %52 = stablehlo.broadcast_in_dim %c_22, dims = [] : (tensor<i32>) -> tensor<8xi32>
      %53 = stablehlo.slice %52 [0:1] : (tensor<8xi32>) -> tensor<1xi32>
      %54 = stablehlo.slice %51 [0:7] : (tensor<8xi32>) -> tensor<7xi32>
      %55 = stablehlo.concatenate %53, %54, dim = 0 : (tensor<1xi32>, tensor<7xi32>) -> tensor<8xi32>
      %56 = stablehlo.broadcast_in_dim %51, dims = [0] : (tensor<8xi32>) -> tensor<8x16x32xi32>
      %57 = stablehlo.broadcast_in_dim %55, dims = [0] : (tensor<8xi32>) -> tensor<8x16x32xi32>
      %58 = stablehlo.compare LE, %57, %50, SIGNED : (tensor<8x16x32xi32>, tensor<8x16x32xi32>) -> tensor<8x16x32xi1>
      %59 = stablehlo.compare LT, %50, %56, SIGNED : (tensor<8x16x32xi32>, tensor<8x16x32xi32>) -> tensor<8x16x32xi1>
      %60 = stablehlo.and %58, %59 : tensor<8x16x32xi1>
      %cst_23 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
      %61 = stablehlo.broadcast_in_dim %cst_23, dims = [] : (tensor<bf16>) -> tensor<8x16x32xbf16>
      %62 = stablehlo.select %60, %49, %61 : tensor<8x16x32xi1>, tensor<8x16x32xbf16>
      %63 = stablehlo.dot_general %62, %7, contracting_dims = [2, 0] x [1, 0], precision = [DEFAULT, DEFAULT] : (tensor<8x16x32xbf16>, tensor<8x32x16xbf16>) -> tensor<16x16xbf16>
      %64 = stablehlo.slice %63 [0:2, 0:16] : (tensor<16x16xbf16>) -> tensor<2x16xbf16>
      %65 = stablehlo.broadcast_in_dim %48, dims = [1, 2] : (tensor<16x32xbf16>) -> tensor<8x16x32xbf16>
      %66 = stablehlo.iota dim = 1 : tensor<8x16x32xi32>
      %67 = func.call @cumsum(%47) : (tensor<8xi32>) -> tensor<8xi32>
      %c_24 = stablehlo.constant dense<0> : tensor<i32>
      %68 = stablehlo.broadcast_in_dim %c_24, dims = [] : (tensor<i32>) -> tensor<8xi32>
      %69 = stablehlo.slice %68 [0:1] : (tensor<8xi32>) -> tensor<1xi32>
      %70 = stablehlo.slice %67 [0:7] : (tensor<8xi32>) -> tensor<7xi32>
      %71 = stablehlo.concatenate %69, %70, dim = 0 : (tensor<1xi32>, tensor<7xi32>) -> tensor<8xi32>
      %72 = stablehlo.broadcast_in_dim %67, dims = [0] : (tensor<8xi32>) -> tensor<8x16x32xi32>
      %73 = stablehlo.broadcast_in_dim %71, dims = [0] : (tensor<8xi32>) -> tensor<8x16x32xi32>
      %74 = stablehlo.compare LE, %73, %66, SIGNED : (tensor<8x16x32xi32>, tensor<8x16x32xi32>) -> tensor<8x16x32xi1>
      %75 = stablehlo.compare LT, %66, %72, SIGNED : (tensor<8x16x32xi32>, tensor<8x16x32xi32>) -> tensor<8x16x32xi1>
      %76 = stablehlo.and %74, %75 : tensor<8x16x32xi1>
      %cst_25 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
      %77 = stablehlo.broadcast_in_dim %cst_25, dims = [] : (tensor<bf16>) -> tensor<8x16x32xbf16>
      %78 = stablehlo.select %76, %65, %77 : tensor<8x16x32xi1>, tensor<8x16x32xbf16>
      %79 = stablehlo.dot_general %78, %8, contracting_dims = [2, 0] x [1, 0], precision = [DEFAULT, DEFAULT] : (tensor<8x16x32xbf16>, tensor<8x32x16xbf16>) -> tensor<16x16xbf16>
      %80 = stablehlo.slice %79 [0:2, 0:16] : (tensor<16x16xbf16>) -> tensor<2x16xbf16>
      %81 = stablehlo.negate %64 : tensor<2x16xbf16>
      %82 = stablehlo.exponential %81 : tensor<2x16xbf16>
      %cst_26 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
      %83 = stablehlo.broadcast_in_dim %cst_26, dims = [] : (tensor<bf16>) -> tensor<2x16xbf16>
      %84 = stablehlo.add %83, %82 : tensor<2x16xbf16>
      %cst_27 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
      %85 = stablehlo.broadcast_in_dim %cst_27, dims = [] : (tensor<bf16>) -> tensor<2x16xbf16>
      %86 = stablehlo.divide %85, %84 : tensor<2x16xbf16>
      %87 = stablehlo.multiply %64, %86 : tensor<2x16xbf16>
      %88 = stablehlo.multiply %87, %80 : tensor<2x16xbf16>
      %cst_28 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
      %89 = stablehlo.pad %88, %cst_28, low = [0, 0], high = [14, 0], interior = [0, 0] : (tensor<2x16xbf16>, tensor<bf16>) -> tensor<16x16xbf16>
      %90 = stablehlo.broadcast_in_dim %89, dims = [1, 2] : (tensor<16x16xbf16>) -> tensor<8x16x16xbf16>
      %91 = stablehlo.iota dim = 1 : tensor<8x16x16xi32>
      %92 = func.call @cumsum(%47) : (tensor<8xi32>) -> tensor<8xi32>
      %c_29 = stablehlo.constant dense<0> : tensor<i32>
      %93 = stablehlo.broadcast_in_dim %c_29, dims = [] : (tensor<i32>) -> tensor<8xi32>
      %94 = stablehlo.slice %93 [0:1] : (tensor<8xi32>) -> tensor<1xi32>
      %95 = stablehlo.slice %92 [0:7] : (tensor<8xi32>) -> tensor<7xi32>
      %96 = stablehlo.concatenate %94, %95, dim = 0 : (tensor<1xi32>, tensor<7xi32>) -> tensor<8xi32>
      %97 = stablehlo.broadcast_in_dim %92, dims = [0] : (tensor<8xi32>) -> tensor<8x16x16xi32>
      %98 = stablehlo.broadcast_in_dim %96, dims = [0] : (tensor<8xi32>) -> tensor<8x16x16xi32>
      %99 = stablehlo.compare LE, %98, %91, SIGNED : (tensor<8x16x16xi32>, tensor<8x16x16xi32>) -> tensor<8x16x16xi1>
      %100 = stablehlo.compare LT, %91, %97, SIGNED : (tensor<8x16x16xi32>, tensor<8x16x16xi32>) -> tensor<8x16x16xi1>
      %101 = stablehlo.and %99, %100 : tensor<8x16x16xi1>
      %cst_30 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
      %102 = stablehlo.broadcast_in_dim %cst_30, dims = [] : (tensor<bf16>) -> tensor<8x16x16xbf16>
      %103 = stablehlo.select %101, %90, %102 : tensor<8x16x16xi1>, tensor<8x16x16xbf16>
      %104 = stablehlo.dot_general %103, %9, contracting_dims = [2, 0] x [1, 0], precision = [DEFAULT, DEFAULT] : (tensor<8x16x16xbf16>, tensor<8x16x32xbf16>) -> tensor<16x32xbf16>
      %105 = stablehlo.slice %104 [0:2, 0:32] : (tensor<16x32xbf16>) -> tensor<2x32xbf16>
      %106 = func.call @argsort_4(%28) : (tensor<2xi32>) -> tensor<2xi32>
      %c_31 = stablehlo.constant dense<0> : tensor<i32>
      %107 = stablehlo.broadcast_in_dim %c_31, dims = [] : (tensor<i32>) -> tensor<2xi32>
      %108 = stablehlo.compare LT, %106, %107, SIGNED : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi1>
      %c_32 = stablehlo.constant dense<2> : tensor<i32>
      %109 = stablehlo.broadcast_in_dim %c_32, dims = [] : (tensor<i32>) -> tensor<2xi32>
      %110 = stablehlo.add %106, %109 : tensor<2xi32>
      %111 = stablehlo.select %108, %110, %106 : tensor<2xi1>, tensor<2xi32>
      %112 = stablehlo.broadcast_in_dim %111, dims = [0] : (tensor<2xi32>) -> tensor<2x1xi32>
      %113 = "stablehlo.gather"(%105, %112) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 32>}> : (tensor<2x32xbf16>, tensor<2x1xi32>) -> tensor<2x32xbf16>
      %114 = stablehlo.convert %113 : (tensor<2x32xbf16>) -> tensor<2x32xf32>
      %115 = stablehlo.reshape %114 : (tensor<2x32xf32>) -> tensor<1x2x32xf32>
      %116 = stablehlo.broadcast_in_dim %values, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x1xf32>
      %117 = stablehlo.broadcast_in_dim %116, dims = [0, 1, 2] : (tensor<1x2x1xf32>) -> tensor<1x2x32xf32>
      %118 = stablehlo.multiply %115, %117 : tensor<1x2x32xf32>
      %cst_33 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
      %119 = stablehlo.reduce(%118 init: %cst_33) applies stablehlo.add across dimensions = [1] : (tensor<1x2x32xf32>, tensor<f32>) -> tensor<1x32xf32>
      %120 = stablehlo.dot_general %13, %10, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<1x32xbf16>, tensor<32x16xbf16>) -> tensor<1x16xbf16>
      %121 = stablehlo.negate %120 : tensor<1x16xbf16>
      %122 = stablehlo.exponential %121 : tensor<1x16xbf16>
      %cst_34 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
      %123 = stablehlo.broadcast_in_dim %cst_34, dims = [] : (tensor<bf16>) -> tensor<1x16xbf16>
      %124 = stablehlo.add %123, %122 : tensor<1x16xbf16>
      %cst_35 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
      %125 = stablehlo.broadcast_in_dim %cst_35, dims = [] : (tensor<bf16>) -> tensor<1x16xbf16>
      %126 = stablehlo.divide %125, %124 : tensor<1x16xbf16>
      %127 = stablehlo.multiply %120, %126 : tensor<1x16xbf16>
      %128 = stablehlo.dot_general %13, %11, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<1x32xbf16>, tensor<32x16xbf16>) -> tensor<1x16xbf16>
      %129 = stablehlo.multiply %127, %128 : tensor<1x16xbf16>
      %130 = stablehlo.dot_general %129, %12, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<1x16xbf16>, tensor<16x32xbf16>) -> tensor<1x32xbf16>
      %131 = stablehlo.convert %iterArg_8 : (tensor<1x1x32xbf16>) -> tensor<1x1x32xf32>
      %132 = stablehlo.reshape %119 : (tensor<1x32xf32>) -> tensor<1x1x32xf32>
      %133 = stablehlo.add %131, %132 : tensor<1x1x32xf32>
      %134 = stablehlo.convert %130 : (tensor<1x32xbf16>) -> tensor<1x32xf32>
      %135 = stablehlo.reshape %134 : (tensor<1x32xf32>) -> tensor<1x1x32xf32>
      %136 = stablehlo.add %133, %135 : tensor<1x1x32xf32>
      %137 = stablehlo.convert %136 : (tensor<1x1x32xf32>) -> tensor<1x1x32xbf16>
      %138 = func.call @dynamic_update_index_in_dim(%iterArg_9, %105, %iterArg_7) : (tensor<3x2x32xbf16>, tensor<2x32xbf16>, tensor<i32>) -> tensor<3x2x32xbf16>
      %139 = func.call @dynamic_update_index_in_dim_5(%iterArg_10, %130, %iterArg_7) : (tensor<3x1x32xbf16>, tensor<1x32xbf16>, tensor<i32>) -> tensor<3x1x32xbf16>
      %c_36 = stablehlo.constant dense<1> : tensor<i32>
      %140 = stablehlo.add %iterArg_7, %c_36 : tensor<i32>
      stablehlo.return %iterArg, %iterArg_1, %iterArg_2, %iterArg_3, %iterArg_4, %iterArg_5, %iterArg_6, %140, %137, %138, %139 : tensor<3x32x8xbf16>, tensor<3x8x32x16xbf16>, tensor<3x8x32x16xbf16>, tensor<3x8x16x32xbf16>, tensor<3x32x16xbf16>, tensor<3x32x16xbf16>, tensor<3x16x32xbf16>, tensor<i32>, tensor<1x1x32xbf16>, tensor<3x2x32xbf16>, tensor<3x1x32xbf16>
    }
    return %5#8, %5#9, %5#10 : tensor<1x1x32xbf16>, tensor<3x2x32xbf16>, tensor<3x1x32xbf16>
  }
  func.func private @dynamic_index_in_dim(%arg0: tensor<3x32x8xbf16>, %arg1: tensor<i32>) -> tensor<32x8xbf16> {
    %c = stablehlo.constant dense<0> : tensor<i32>
    %c_0 = stablehlo.constant dense<0> : tensor<i32>
    %0 = stablehlo.dynamic_slice %arg0, %arg1, %c, %c_0, sizes = [1, 32, 8] : (tensor<3x32x8xbf16>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x32x8xbf16>
    %1 = stablehlo.reshape %0 : (tensor<1x32x8xbf16>) -> tensor<32x8xbf16>
    return %1 : tensor<32x8xbf16>
  }
  func.func private @dynamic_index_in_dim_0(%arg0: tensor<3x8x32x16xbf16>, %arg1: tensor<i32>) -> tensor<8x32x16xbf16> {
    %c = stablehlo.constant dense<0> : tensor<i32>
    %c_0 = stablehlo.constant dense<0> : tensor<i32>
    %c_1 = stablehlo.constant dense<0> : tensor<i32>
    %0 = stablehlo.dynamic_slice %arg0, %arg1, %c, %c_0, %c_1, sizes = [1, 8, 32, 16] : (tensor<3x8x32x16xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x8x32x16xbf16>
    %1 = stablehlo.reshape %0 : (tensor<1x8x32x16xbf16>) -> tensor<8x32x16xbf16>
    return %1 : tensor<8x32x16xbf16>
  }
  func.func private @dynamic_index_in_dim_1(%arg0: tensor<3x8x16x32xbf16>, %arg1: tensor<i32>) -> tensor<8x16x32xbf16> {
    %c = stablehlo.constant dense<0> : tensor<i32>
    %c_0 = stablehlo.constant dense<0> : tensor<i32>
    %c_1 = stablehlo.constant dense<0> : tensor<i32>
    %0 = stablehlo.dynamic_slice %arg0, %arg1, %c, %c_0, %c_1, sizes = [1, 8, 16, 32] : (tensor<3x8x16x32xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x8x16x32xbf16>
    %1 = stablehlo.reshape %0 : (tensor<1x8x16x32xbf16>) -> tensor<8x16x32xbf16>
    return %1 : tensor<8x16x32xbf16>
  }
  func.func private @dynamic_index_in_dim_2(%arg0: tensor<3x32x16xbf16>, %arg1: tensor<i32>) -> tensor<32x16xbf16> {
    %c = stablehlo.constant dense<0> : tensor<i32>
    %c_0 = stablehlo.constant dense<0> : tensor<i32>
    %0 = stablehlo.dynamic_slice %arg0, %arg1, %c, %c_0, sizes = [1, 32, 16] : (tensor<3x32x16xbf16>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x32x16xbf16>
    %1 = stablehlo.reshape %0 : (tensor<1x32x16xbf16>) -> tensor<32x16xbf16>
    return %1 : tensor<32x16xbf16>
  }
  func.func private @dynamic_index_in_dim_3(%arg0: tensor<3x16x32xbf16>, %arg1: tensor<i32>) -> tensor<16x32xbf16> {
    %c = stablehlo.constant dense<0> : tensor<i32>
    %c_0 = stablehlo.constant dense<0> : tensor<i32>
    %0 = stablehlo.dynamic_slice %arg0, %arg1, %c, %c_0, sizes = [1, 16, 32] : (tensor<3x16x32xbf16>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x16x32xbf16>
    %1 = stablehlo.reshape %0 : (tensor<1x16x32xbf16>) -> tensor<16x32xbf16>
    return %1 : tensor<16x32xbf16>
  }
  func.func private @argsort(%arg0: tensor<2xi32>) -> tensor<2xi32> {
    %0 = stablehlo.iota dim = 0 : tensor<2xi32>
    %1:2 = "stablehlo.sort"(%arg0, %0) <{dimension = 0 : i64, is_stable = true}> ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>, %arg3: tensor<i32>, %arg4: tensor<i32>):
      %2 = stablehlo.compare LT, %arg1, %arg2, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
    }) : (tensor<2xi32>, tensor<2xi32>) -> (tensor<2xi32>, tensor<2xi32>)
    return %1#1 : tensor<2xi32>
  }
  func.func private @clip(%arg0: tensor<2xi32>, %arg1: tensor<i32>) -> tensor<2xi32> {
    %0 = stablehlo.convert %arg1 : tensor<i32>
    %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<i32>) -> tensor<2xi32>
    %2 = stablehlo.maximum %1, %arg0 : tensor<2xi32>
    return %2 : tensor<2xi32>
  }
  func.func private @cumsum(%arg0: tensor<8xi32>) -> tensor<8xi32> {
    %c = stablehlo.constant dense<0> : tensor<i32>
    %0 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i32>) -> tensor<i32>
    %1 = "stablehlo.reduce_window"(%arg0, %0) <{base_dilations = array<i64: 1>, padding = dense<[[7, 0]]> : tensor<1x2xi64>, window_dilations = array<i64: 1>, window_dimensions = array<i64: 8>, window_strides = array<i64: 1>}> ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %2 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %2 : tensor<i32>
    }) : (tensor<8xi32>, tensor<i32>) -> tensor<8xi32>
    return %1 : tensor<8xi32>
  }
  func.func private @argsort_4(%arg0: tensor<2xi32>) -> tensor<2xi32> {
    %0 = stablehlo.iota dim = 0 : tensor<2xi32>
    %1:2 = "stablehlo.sort"(%arg0, %0) <{dimension = 0 : i64, is_stable = true}> ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>, %arg3: tensor<i32>, %arg4: tensor<i32>):
      %2 = stablehlo.compare LT, %arg1, %arg2, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
    }) : (tensor<2xi32>, tensor<2xi32>) -> (tensor<2xi32>, tensor<2xi32>)
    return %1#1 : tensor<2xi32>
  }
  func.func private @dynamic_update_index_in_dim(%arg0: tensor<3x2x32xbf16>, %arg1: tensor<2x32xbf16>, %arg2: tensor<i32>) -> tensor<3x2x32xbf16> {
    %0 = stablehlo.broadcast_in_dim %arg1, dims = [1, 2] : (tensor<2x32xbf16>) -> tensor<1x2x32xbf16>
    %c = stablehlo.constant dense<0> : tensor<i32>
    %c_0 = stablehlo.constant dense<0> : tensor<i32>
    %1 = stablehlo.dynamic_update_slice %arg0, %0, %arg2, %c, %c_0 : (tensor<3x2x32xbf16>, tensor<1x2x32xbf16>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x2x32xbf16>
    return %1 : tensor<3x2x32xbf16>
  }
  func.func private @dynamic_update_index_in_dim_5(%arg0: tensor<3x1x32xbf16>, %arg1: tensor<1x32xbf16>, %arg2: tensor<i32>) -> tensor<3x1x32xbf16> {
    %0 = stablehlo.broadcast_in_dim %arg1, dims = [1, 2] : (tensor<1x32xbf16>) -> tensor<1x1x32xbf16>
    %c = stablehlo.constant dense<0> : tensor<i32>
    %c_0 = stablehlo.constant dense<0> : tensor<i32>
    %1 = stablehlo.dynamic_update_slice %arg0, %0, %arg2, %c, %c_0 : (tensor<3x1x32xbf16>, tensor<1x1x32xbf16>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x1x32xbf16>
    return %1 : tensor<3x1x32xbf16>
  }
}
