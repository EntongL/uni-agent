import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_matmul_mul_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                             batch_size, in_features, out_features,
                             BLOCK_I: tl.constexpr, BLOCK_B: tl.constexpr, BLOCK_O: tl.constexpr):
    b_off = tl.arange(0, BLOCK_B)
    i_off = tl.arange(0, BLOCK_I)
    o_off = tl.arange(0, BLOCK_O)

    b_mask = b_off < batch_size
    i_mask = i_off < in_features

    # x is (batch_size, in_features), load as (BLOCK_B, BLOCK_I)
    x = tl.load(x_ptr + b_off[:, None] * in_features + i_off[None, :],
                mask=b_mask[:, None] & i_mask[None, :], other=0.0)
    # weight is (out_features, in_features), load as (BLOCK_I, BLOCK_O)
    # w[i, o] = weight[o, i]
    w = tl.load(weight_ptr + o_off[None, :] * in_features + i_off[:, None],
                mask=i_mask[:, None], other=0.0)
    # result[b, o] = sum_i x[b, i] * w[i, o]
    # x: (BLOCK_B, BLOCK_I), w: (BLOCK_I, BLOCK_O)
    result = tl.sum(x[:, :, None] * w[None, :, :], axis=1)  # (BLOCK_B, BLOCK_O)

    # triu mask: for (batch_size, out_features) matrix, keep if col >= row
    triu_mask = o_off[None, :] >= b_off[:, None]
    result = tl.where(triu_mask & b_mask[:, None], result, 0.0)

    bias = tl.load(bias_ptr + o_off)
    out = result * bias[None, :]
    tl.store(out_ptr + b_off[:, None] * out_features + o_off[None, :], out,
             mask=b_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=x.dtype)
        BLOCK_I = 4
        BLOCK_B = 16
        BLOCK_O = 64
        grid = (1,)
        _triu_matmul_mul_kernel[grid](
            x, self.weight, self.bias, out,
            x.shape[0], self.in_features, self.out_features,
            BLOCK_I=BLOCK_I, BLOCK_B=BLOCK_B, BLOCK_O=BLOCK_O,
        )
        return out
