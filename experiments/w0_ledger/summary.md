# W0 台账摘要：NPUKernelBench

- 算子目录总数：182，definition+workload 齐全：182
- 至少一个轴在用例间变化（可作多 shape 隐藏集）：181
- 隐藏用例数合计：9092

## 按 level

| level | 算子数 | 用例数中位 | 用例数合计 |
|---|---|---|---|
| level1 | 33 | 50 | 1687 |
| level2 | 30 | 50 | 1524 |
| level3 | 21 | 50 | 1056 |
| level4 | 98 | 50 | 4825 |

## 按族（自动归类，需人工复核）

| 族 | 算子数 | 其中多 shape | level 分布 |
|---|---|---|---|
| attention | 94 | 93 | level2:5, level4:89 |
| norm | 14 | 14 | level1:2, level2:12 |
| other | 12 | 12 | level1:12 |
| matmul | 12 | 12 | level3:6, level4:6 |
| index | 9 | 9 | level1:9 |
| elementwise | 6 | 6 | level1:2, level2:3, level4:1 |
| routing | 5 | 5 | level2:5 |
| conv | 5 | 5 | level3:5 |
| pool | 3 | 3 | level1:3 |
| reduce | 3 | 3 | level1:3 |
| quantization | 3 | 3 | level2:3 |
| loss | 2 | 2 | level1:2 |
| sampling | 2 | 2 | level2:1, level3:1 |
| interpolate | 2 | 2 | level3:2 |
| fft | 1 | 1 | level2:1 |
| image | 1 | 1 | level3:1 |
| crop_and_resize | 1 | 1 | level3:1 |
| deformable_offsets | 1 | 1 | level3:1 |
| iou | 1 | 1 | level3:1 |
| resize_nearest | 1 | 1 | level3:1 |
| roi_align | 1 | 1 | level3:1 |
| spatial_transformer | 1 | 1 | level3:1 |
| sequence | 1 | 1 | level4:1 |
| linear_attention | 1 | 1 | level4:1 |

## 与 AscendKernelBench RL 题的名称重合（粗匹配 9 组）

- `level1/Cumsum` ↔ `level1/25_cumsum`
- `level1/Cumsum` ↔ `level1/27_masked_cumsum`
- `level1/GELU` ↔ `level1/7_GELU_`
- `level2/AttentionSoftmaxWithSoftcappingAndDropout` ↔ `level1/8_Softmax`
- `level2/MaskedSoftmaxWithAttentionDropoutBackward` ↔ `level1/8_Softmax`
- `level2/MoeGatingTopKSoftmax` ↔ `level1/8_Softmax`
- `level4/ChunkLocalCumsum` ↔ `level1/25_cumsum`
- `level4/JaggedSoftmax` ↔ `level1/8_Softmax`
- `level4/JaggedSoftmaxBwd` ↔ `level1/8_Softmax`
