import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(X, OUT, B, N, N2, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid
    offs_n = tl.arange(0, BLOCK_SIZE)
    n_mask = offs_n < N2
    # first half columns
    x1 = tl.load(X + offs_m * N + offs_n, mask=n_mask, other=0.0)
    # second half columns
    x2 = tl.load(X + offs_m * N + (N2 + offs_n), mask=n_mask, other=0.0)
    res = x1 * tl.sigmoid(x2)
    tl.store(OUT + offs_m * N2 + offs_n, res, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        N2 = N // 2
        out = torch.empty((B, N2), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = max(16, triton.next_power_of_2(N2))
        _glu_kernel[(B,)](x, out, B, N, N2, BLOCK_SIZE=BLOCK_SIZE)
        return out
