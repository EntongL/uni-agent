import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(X, OUT, M, N, BLOCK_N: tl.constexpr):
    i = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    base = X + i * N + offs_n
    vals = tl.load(base, mask=mask_n, other=0.0)
    vals = tl.maximum(vals, 0.0)
    o1 = OUT + (2 * i) * N + offs_n
    o2 = OUT + (2 * i + 1) * N + offs_n
    tl.store(o1, vals, mask=mask_n)
    tl.store(o2, vals, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((2 * M, N), dtype=x.dtype, device=x.device)
        BLOCK_N = max(16, triton.next_power_of_2(N))
        _relu_repeat_interleave_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
