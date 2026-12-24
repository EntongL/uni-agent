import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_matmul_mul_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                             in_features, out_features,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    # x is [batch, in_features], weight is [out_features, in_features]
    # result[row, col] = sum_k x[row, k] * weight[col, k]
    # then triu: keep only col >= row, else 0
    # then mul by bias[col]

    x_row = tl.load(x_ptr + row * in_features + tl.arange(0, BLOCK_M))
    # weight is [out_features, in_features], we need weight[col, k] for col in range
    # load a tile of weight: [BLOCK_N, BLOCK_M]
    col_offsets = tl.arange(0, BLOCK_N)
    w_tile = tl.load(weight_ptr + (row + col_offsets) * in_features + tl.arange(0, BLOCK_M))
    # w_tile is [BLOCK_N, BLOCK_M], x_row is [BLOCK_M]
    # dot: sum over k
    result = tl.sum(w_tile * x_row[None, :], axis=1)  # [BLOCK_N]
    # triu mask: col >= row
    mask = (row + col_offsets) >= row
    result = tl.where(mask, result, 0.0)
    # mul by bias
    bias_val = tl.load(bias_ptr + row + col_offsets)
    result = result * bias_val
    tl.store(out_ptr + row * out_features + col_offsets, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=x.dtype)
        BLOCK_M = 4  # in_features is 3, pad to 4
        BLOCK_N = 64  # out_features is 64
        grid = (x.shape[0],)
        _triu_matmul_mul_kernel[grid](
            x, self.weight, self.bias, out,
            self.in_features, self.out_features,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
