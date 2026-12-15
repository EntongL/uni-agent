# NPUKernelBench 五池划分

随机种子 20261215；排除族 ['attention', 'linear_attention']；留出族 ['conv', 'interpolate', 'pool']

| 池 | 算子数 | 隐藏用例数 | 族分布 |
|---|---|---|---|
| unseen_test | 40 | 2082 | other:4, norm:4, matmul:4, elementwise:3, reduce:3, index:3, quantization:3, routing:3, loss:2, sampling:2, fft:1, image:1, crop_and_resize:1, deformable_offsets:1, iou:1, resize_nearest:1, roi_align:1, spatial_transformer:1, sequence:1 |
| holdout_family | 10 | 605 | conv:5, pool:3, interpolate:2 |
| final_confirm | 30 | 1426 | norm:7, other:6, index:6, matmul:6, elementwise:3, routing:2 |
| reserve | 7 | 340 | norm:3, other:2, matmul:2 |
| excluded_attention | 95 | 4639 | attention:94, linear_attention:1 |

## 各池算子清单

### unseen_test（40）

`level3/CropAndResize`, `level3/DeformableOffsets`, `level1/Abs`, `level4/FluxTimestepGuidanceProjectionEmbedding`, `level2/GaussianTopkSparseActivation`, `level2/HyenaFftSizePaddingRfft`, `level3/Col2ImV2`, `level1/IndexPut`, `level1/Pad`, `level1/Split`, `level3/IouV2`, `level1/CTCLoss`, `level1/NLLLoss`, `level4/FFN`, `level3/MatmulTransA`, `level4/QuantMatmulReduceSum`, `level4/WeightQuantBatchmatmul`, `level2/FusedAddRmsnorm`, `level2/FusedResidualRmsNormBackward`, `level2/KvCacheUpdateWithRopeBackward`, `level1/LayerNorm`, `level1/DynamicQuant`, `level1/EmbeddingDenseBackward`, `level1/Nonzero`, `level1/RepeatInterleave`, `level2/DequantSwigluQuant`, `level2/QuantScatter`, `level2/SwigluQuant`, `level1/Cumsum`, `level1/MaxPool3d`, `level1/Sum`, `level3/ResizeNearest`, `level3/RoiAlign`, `level2/MoeFinalizeRouting`, `level2/MoeGroupScoreAggregationAndMasking`, `level2/MoeInitRouting`, `level3/GridSample`, `level2/TopKTopP`, `level4/LSTM`, `level3/SpatialTransformer`

### holdout_family（10）

`level3/ConvDepthwise2d`, `level3/ConvStandard1d`, `level3/ConvStandard2d`, `level3/ConvStandard3d`, `level3/ConvTranspose2d`, `level3/ResizeBilinear`, `level3/UpsampleNearest3d`, `level1/AdaptiveAvgPool3d`, `level1/AvgPool3d`, `level1/Interpolate`

### final_confirm（30）

`level1/Add`, `level2/TanhGatedResidualAddBackward`, `level2/TimeDecayExponentialStabilization`, `level1/Gather`, `level1/Index`, `level1/Permute`, `level1/Scatter`, `level1/Sort`, `level1/TopK`, `level3/GroupedGEMM`, `level3/GroupedMatmul`, `level4/GroupedMatmulSwigluQuant`, `level4/GroupedMatmulSwigluQuantV2`, `level3/MatmulTransB`, `level4/QuantMatmul`, `level2/AdaptiveInstanceNormalization2DBackward`, `level2/EmbeddingWithInitialLayernormBackward`, `level1/GroupNorm`, `level2/GroupNormSwish`, `level2/KvRmsnormRopeCache`, `level2/MultimodalRopePositionComputationWithGridBasedIndexing`, `level2/RotaryMul`, `level1/AdamW`, `level1/Cat`, `level1/GELU`, `level1/Histc`, `level1/IOU`, `level1/Repeat`, `level2/MoeComputeExpertTokens`, `level2/MoeGatingTopKSoftmax`

### reserve（7）

`level3/BatchMatmul`, `level3/MatmulBothTrans`, `level2/Batched2DRopePositionEncodingBackward`, `level2/FusedRopeWithQkNormAndKvCacheUpdate`, `level2/InterleaveRope`, `level1/NMS`, `level1/SwiGLU`


## 污染检查：测试池 vs AscendKernelBench 50 道（建库 + RL）

粗匹配到 14 组，需人工复核；确认语义相同的，从建库/RL 侧剔除。

| 测试池 | NPUKernelBench | AscendKernelBench |
|---|---|---|
| final_confirm | `level1/GELU` | `level1/7_GELU_` |
| final_confirm | `level1/GroupNorm` | `level2/8_GroupNorm_` |
| final_confirm | `level2/EmbeddingWithInitialLayernormBackward` | `level2/6_LayerNorm` |
| final_confirm | `level2/GroupNormSwish` | `level2/8_GroupNorm_` |
| final_confirm | `level2/KvRmsnormRopeCache` | `level2/9_RMSNorm_` |
| final_confirm | `level2/MoeGatingTopKSoftmax` | `level1/8_Softmax` |
| holdout_family | `level3/ConvStandard1d` | `level3/10_conv_standard_1D` |
| holdout_family | `level3/ConvStandard2d` | `level3/7_conv_standard_2D__square_input__square_kernel` |
| holdout_family | `level3/ConvStandard2d` | `level3/8_conv_standard_2D_square_input_asymmetric_kernel___dilated____padded__` |
| unseen_test | `level1/Cumsum` | `level1/25_cumsum` |
| unseen_test | `level1/Cumsum` | `level1/27_masked_cumsum` |
| unseen_test | `level1/LayerNorm` | `level2/6_LayerNorm` |
| unseen_test | `level2/FusedAddRmsnorm` | `level2/9_RMSNorm_` |
| unseen_test | `level2/FusedResidualRmsNormBackward` | `level2/9_RMSNorm_` |
