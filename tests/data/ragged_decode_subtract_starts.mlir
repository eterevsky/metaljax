// The ragged DECODE form (execute_test.py `_ragged_decode_forms` D1) exactly
// as jax 0.12.0.1 lowers it (module renamed from @jit_rgd_d1).  Its interval
// starts are jax 0.12's spelling, `group_ends - group_sizes`
// (`stablehlo.subtract %cumsum, %counts`); ragged_decode_concat_starts.mlir
// is the same program from jax 0.11.2 (the concatenate spelling), and the
// two differ only there.
module @jit_rgx_subtract attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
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
        %132 = stablehlo.add %arg8, %arg9 : tensor<i32>
        stablehlo.return %132 : tensor<i32>
      }) : (tensor<8xi32>, tensor<2x1xi32>, tensor<2xi32>) -> tensor<8xi32>
      %cst_21 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
      %48 = stablehlo.pad %37, %cst_21, low = [0, 0], high = [14, 0], interior = [0, 0] : (tensor<2x32xbf16>, tensor<bf16>) -> tensor<16x32xbf16>
      %49 = stablehlo.broadcast_in_dim %48, dims = [1, 2] : (tensor<16x32xbf16>) -> tensor<8x16x32xbf16>
      %50 = stablehlo.iota dim = 1 : tensor<8x16x32xi32>
      %51 = func.call @cumsum(%47) : (tensor<8xi32>) -> tensor<8xi32>
      %52 = stablehlo.subtract %51, %47 : tensor<8xi32>
      %53 = stablehlo.broadcast_in_dim %51, dims = [0] : (tensor<8xi32>) -> tensor<8x16x32xi32>
      %54 = stablehlo.broadcast_in_dim %52, dims = [0] : (tensor<8xi32>) -> tensor<8x16x32xi32>
      %55 = stablehlo.compare LE, %54, %50, SIGNED : (tensor<8x16x32xi32>, tensor<8x16x32xi32>) -> tensor<8x16x32xi1>
      %56 = stablehlo.compare LT, %50, %53, SIGNED : (tensor<8x16x32xi32>, tensor<8x16x32xi32>) -> tensor<8x16x32xi1>
      %57 = stablehlo.and %55, %56 : tensor<8x16x32xi1>
      %cst_22 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
      %58 = stablehlo.broadcast_in_dim %cst_22, dims = [] : (tensor<bf16>) -> tensor<8x16x32xbf16>
      %59 = stablehlo.select %57, %49, %58 : tensor<8x16x32xi1>, tensor<8x16x32xbf16>
      %60 = stablehlo.dot_general %59, %7, contracting_dims = [2, 0] x [1, 0], precision = [DEFAULT, DEFAULT] : (tensor<8x16x32xbf16>, tensor<8x32x16xbf16>) -> tensor<16x16xbf16>
      %61 = stablehlo.slice %60 [0:2, 0:16] : (tensor<16x16xbf16>) -> tensor<2x16xbf16>
      %62 = stablehlo.broadcast_in_dim %48, dims = [1, 2] : (tensor<16x32xbf16>) -> tensor<8x16x32xbf16>
      %63 = stablehlo.iota dim = 1 : tensor<8x16x32xi32>
      %64 = func.call @cumsum(%47) : (tensor<8xi32>) -> tensor<8xi32>
      %65 = stablehlo.subtract %64, %47 : tensor<8xi32>
      %66 = stablehlo.broadcast_in_dim %64, dims = [0] : (tensor<8xi32>) -> tensor<8x16x32xi32>
      %67 = stablehlo.broadcast_in_dim %65, dims = [0] : (tensor<8xi32>) -> tensor<8x16x32xi32>
      %68 = stablehlo.compare LE, %67, %63, SIGNED : (tensor<8x16x32xi32>, tensor<8x16x32xi32>) -> tensor<8x16x32xi1>
      %69 = stablehlo.compare LT, %63, %66, SIGNED : (tensor<8x16x32xi32>, tensor<8x16x32xi32>) -> tensor<8x16x32xi1>
      %70 = stablehlo.and %68, %69 : tensor<8x16x32xi1>
      %cst_23 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
      %71 = stablehlo.broadcast_in_dim %cst_23, dims = [] : (tensor<bf16>) -> tensor<8x16x32xbf16>
      %72 = stablehlo.select %70, %62, %71 : tensor<8x16x32xi1>, tensor<8x16x32xbf16>
      %73 = stablehlo.dot_general %72, %8, contracting_dims = [2, 0] x [1, 0], precision = [DEFAULT, DEFAULT] : (tensor<8x16x32xbf16>, tensor<8x32x16xbf16>) -> tensor<16x16xbf16>
      %74 = stablehlo.slice %73 [0:2, 0:16] : (tensor<16x16xbf16>) -> tensor<2x16xbf16>
      %75 = stablehlo.negate %61 : tensor<2x16xbf16>
      %76 = stablehlo.exponential %75 : tensor<2x16xbf16>
      %cst_24 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
      %77 = stablehlo.broadcast_in_dim %cst_24, dims = [] : (tensor<bf16>) -> tensor<2x16xbf16>
      %78 = stablehlo.add %77, %76 : tensor<2x16xbf16>
      %cst_25 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
      %79 = stablehlo.broadcast_in_dim %cst_25, dims = [] : (tensor<bf16>) -> tensor<2x16xbf16>
      %80 = stablehlo.divide %79, %78 : tensor<2x16xbf16>
      %81 = stablehlo.multiply %61, %80 : tensor<2x16xbf16>
      %82 = stablehlo.multiply %81, %74 : tensor<2x16xbf16>
      %cst_26 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
      %83 = stablehlo.pad %82, %cst_26, low = [0, 0], high = [14, 0], interior = [0, 0] : (tensor<2x16xbf16>, tensor<bf16>) -> tensor<16x16xbf16>
      %84 = stablehlo.broadcast_in_dim %83, dims = [1, 2] : (tensor<16x16xbf16>) -> tensor<8x16x16xbf16>
      %85 = stablehlo.iota dim = 1 : tensor<8x16x16xi32>
      %86 = func.call @cumsum(%47) : (tensor<8xi32>) -> tensor<8xi32>
      %87 = stablehlo.subtract %86, %47 : tensor<8xi32>
      %88 = stablehlo.broadcast_in_dim %86, dims = [0] : (tensor<8xi32>) -> tensor<8x16x16xi32>
      %89 = stablehlo.broadcast_in_dim %87, dims = [0] : (tensor<8xi32>) -> tensor<8x16x16xi32>
      %90 = stablehlo.compare LE, %89, %85, SIGNED : (tensor<8x16x16xi32>, tensor<8x16x16xi32>) -> tensor<8x16x16xi1>
      %91 = stablehlo.compare LT, %85, %88, SIGNED : (tensor<8x16x16xi32>, tensor<8x16x16xi32>) -> tensor<8x16x16xi1>
      %92 = stablehlo.and %90, %91 : tensor<8x16x16xi1>
      %cst_27 = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
      %93 = stablehlo.broadcast_in_dim %cst_27, dims = [] : (tensor<bf16>) -> tensor<8x16x16xbf16>
      %94 = stablehlo.select %92, %84, %93 : tensor<8x16x16xi1>, tensor<8x16x16xbf16>
      %95 = stablehlo.dot_general %94, %9, contracting_dims = [2, 0] x [1, 0], precision = [DEFAULT, DEFAULT] : (tensor<8x16x16xbf16>, tensor<8x16x32xbf16>) -> tensor<16x32xbf16>
      %96 = stablehlo.slice %95 [0:2, 0:32] : (tensor<16x32xbf16>) -> tensor<2x32xbf16>
      %97 = func.call @argsort_4(%28) : (tensor<2xi32>) -> tensor<2xi32>
      %c_28 = stablehlo.constant dense<0> : tensor<i32>
      %98 = stablehlo.broadcast_in_dim %c_28, dims = [] : (tensor<i32>) -> tensor<2xi32>
      %99 = stablehlo.compare LT, %97, %98, SIGNED : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi1>
      %c_29 = stablehlo.constant dense<2> : tensor<i32>
      %100 = stablehlo.broadcast_in_dim %c_29, dims = [] : (tensor<i32>) -> tensor<2xi32>
      %101 = stablehlo.add %97, %100 : tensor<2xi32>
      %102 = stablehlo.select %99, %101, %97 : tensor<2xi1>, tensor<2xi32>
      %103 = stablehlo.broadcast_in_dim %102, dims = [0] : (tensor<2xi32>) -> tensor<2x1xi32>
      %104 = "stablehlo.gather"(%96, %103) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 32>}> : (tensor<2x32xbf16>, tensor<2x1xi32>) -> tensor<2x32xbf16>
      %105 = stablehlo.convert %104 : (tensor<2x32xbf16>) -> tensor<2x32xf32>
      %106 = stablehlo.reshape %105 : (tensor<2x32xf32>) -> tensor<1x2x32xf32>
      %107 = stablehlo.broadcast_in_dim %values, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x1xf32>
      %108 = stablehlo.broadcast_in_dim %107, dims = [0, 1, 2] : (tensor<1x2x1xf32>) -> tensor<1x2x32xf32>
      %109 = stablehlo.multiply %106, %108 : tensor<1x2x32xf32>
      %cst_30 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
      %110 = stablehlo.reduce(%109 init: %cst_30) applies stablehlo.add across dimensions = [1] : (tensor<1x2x32xf32>, tensor<f32>) -> tensor<1x32xf32>
      %111 = stablehlo.dot_general %13, %10, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<1x32xbf16>, tensor<32x16xbf16>) -> tensor<1x16xbf16>
      %112 = stablehlo.negate %111 : tensor<1x16xbf16>
      %113 = stablehlo.exponential %112 : tensor<1x16xbf16>
      %cst_31 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
      %114 = stablehlo.broadcast_in_dim %cst_31, dims = [] : (tensor<bf16>) -> tensor<1x16xbf16>
      %115 = stablehlo.add %114, %113 : tensor<1x16xbf16>
      %cst_32 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
      %116 = stablehlo.broadcast_in_dim %cst_32, dims = [] : (tensor<bf16>) -> tensor<1x16xbf16>
      %117 = stablehlo.divide %116, %115 : tensor<1x16xbf16>
      %118 = stablehlo.multiply %111, %117 : tensor<1x16xbf16>
      %119 = stablehlo.dot_general %13, %11, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<1x32xbf16>, tensor<32x16xbf16>) -> tensor<1x16xbf16>
      %120 = stablehlo.multiply %118, %119 : tensor<1x16xbf16>
      %121 = stablehlo.dot_general %120, %12, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<1x16xbf16>, tensor<16x32xbf16>) -> tensor<1x32xbf16>
      %122 = stablehlo.convert %iterArg_8 : (tensor<1x1x32xbf16>) -> tensor<1x1x32xf32>
      %123 = stablehlo.reshape %110 : (tensor<1x32xf32>) -> tensor<1x1x32xf32>
      %124 = stablehlo.add %122, %123 : tensor<1x1x32xf32>
      %125 = stablehlo.convert %121 : (tensor<1x32xbf16>) -> tensor<1x32xf32>
      %126 = stablehlo.reshape %125 : (tensor<1x32xf32>) -> tensor<1x1x32xf32>
      %127 = stablehlo.add %124, %126 : tensor<1x1x32xf32>
      %128 = stablehlo.convert %127 : (tensor<1x1x32xf32>) -> tensor<1x1x32xbf16>
      %129 = func.call @dynamic_update_index_in_dim(%iterArg_9, %96, %iterArg_7) : (tensor<3x2x32xbf16>, tensor<2x32xbf16>, tensor<i32>) -> tensor<3x2x32xbf16>
      %130 = func.call @dynamic_update_index_in_dim_5(%iterArg_10, %121, %iterArg_7) : (tensor<3x1x32xbf16>, tensor<1x32xbf16>, tensor<i32>) -> tensor<3x1x32xbf16>
      %c_33 = stablehlo.constant dense<1> : tensor<i32>
      %131 = stablehlo.add %iterArg_7, %c_33 : tensor<i32>
      stablehlo.return %iterArg, %iterArg_1, %iterArg_2, %iterArg_3, %iterArg_4, %iterArg_5, %iterArg_6, %131, %128, %129, %130 : tensor<3x32x8xbf16>, tensor<3x8x32x16xbf16>, tensor<3x8x32x16xbf16>, tensor<3x8x16x32xbf16>, tensor<3x32x16xbf16>, tensor<3x32x16xbf16>, tensor<3x16x32xbf16>, tensor<i32>, tensor<1x1x32xbf16>, tensor<3x2x32xbf16>, tensor<3x1x32xbf16>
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
