import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_sum_kernel(X, W, B, OUT,
                   M, N, eps,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    mask_m = offs_m[:, None] < M
    x = tl.load(x_ptrs, mask=mask_m, other=0.0)

    mean = tl.sum(x, 1) / N
    xc = x - mean[:, None]
    var = tl.sum(xc * xc, 1) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + offs_n)
    b = tl.load(B + offs_n)

    y = xc * rstd[:, None] * w[None, :] + b[None, :]
    y = tl.where(mask_m, y, 0.0)

    row_sum = tl.sum(y, 1)
    out_ptrs = OUT + offs_m
    tl.store(out_ptrs, row_sum, mask=offs_m < M)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.num_features = num_features
        self.layer_norm = nn.LayerNorm(num_features)
        self.eps = self.layer_norm.eps

    def forward(self, x):
        w = self.layer_norm.weight
        b = self.layer_norm.bias
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = 16
        grid = (triton.cdiv(M, BLOCK_M),)
        _ln_sum_kernel[grid](x, w, b, out, M, N, self.eps,
                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
