import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_triu_bias_kernel(x, w, b_lin, bias, out,
                             batch_size, in_features, out_features,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    row_start = tl.program_id(0) * BLOCK_M
    col_start = tl.program_id(1) * BLOCK_N

    rows = row_start + tl.arange(0, BLOCK_M)
    cols = col_start + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x.dtype)
    for k_start in range(0, in_features, BLOCK_K):
        ks = k_start + tl.arange(0, BLOCK_K)
        x_tile = tl.load(x + rows[:, None] * in_features + ks[None, :])
        # w is out_features x in_features (PyTorch Linear weight)
        w_tile = tl.load(w + cols[:, None] * in_features + ks[None, :])
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # add linear bias b_lin[col]
    acc += tl.load(b_lin + cols)[None, :]

    # triu mask: keep where col >= row (diagonal 0)
    mask_tri = cols[None, :] >= rows[:, None]
    acc = tl.where(mask_tri, acc, 0)

    # add bias[col]
    acc += tl.load(bias + cols)[None, :]

    mask_bounds = (rows[:, None] < batch_size) & (cols[None, :] < out_features)
    tl.store(out + rows[:, None] * out_features + cols[None, :], acc, mask=mask_bounds)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        batch_size = x.shape[0]
        in_features = self.in_features
        out_features = self.out_features
        out = torch.empty((batch_size, out_features), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(batch_size, BLOCK_M), triton.cdiv(out_features, BLOCK_N))
        _linear_triu_bias_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            batch_size, in_features, out_features,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
