module {
tt.func private @scale_mul__fp16S128S_fp32__(%arg0: tensor<128xf16>, %arg1: f32) -> tensor<128xf32> attributes {noinline = false} {
    %0 = arith.extf %arg0 : tensor<128xf16> to tensor<128xf32>
    %1 = tt.splat %arg1 : f32 -> tensor<128xf32>
    %2 = arith.mulf %0, %1 : tensor<128xf32>
    tt.return %2 : tensor<128xf32>
}
}
