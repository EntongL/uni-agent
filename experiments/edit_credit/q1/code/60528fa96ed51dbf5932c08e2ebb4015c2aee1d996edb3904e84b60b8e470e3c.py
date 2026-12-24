import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _fused_hardsigmoid_hardtanh(X, OUT, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask, other=0.0)
    # hardsigmoid: clamp(x * (1/6) + 0.5, 0, 1)
    x = x * (1.0 / 6.0) + 0.5
    x = tl.maximum(x, 0.0)
    x = tl.minimum(x, 1.0)
    # hardtanh: clamp(x, 1, 6)
    x = tl.maximum(x, 1.0)
    x = tl.minimum(x, 6.0)
    tl.store(OUT + offsets, x, mask=mask)


@triton.jit
def _logsumexp_dim1(X, OUT, M, N, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offsets_n = tl.arange(0, BLOCK_N)
    mask_n = offsets_n < N
    x_row = tl.load(X + pid_m * N + offsets_n, mask=mask_n, other=float('-inf'))
    m = tl.max(x_row, axis=0)
    safe_m = tl.where(m == float('-inf'), 0.0, m)
    exp_shifted = tl.exp(x_row - safe_m)
    s = tl.sum(exp_shifted, axis=0)
    result = tl.where(m == float('-inf'), float('-inf'), tl.log(s) + m)
    tl.store(OUT + pid_m, result)


class ModelNew(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.alpha = 1
        self.beta = 6
        self.M = size[0]
        self.N = size[1]

    def forward(self, x):
        M, N = x.shape
        total_elements = M * N
        BLOCK_SIZE_EW = 1024
        grid_ew = (triton.cdiv(total_elements, BLOCK_SIZE_EW),)
        intermediate = torch.empty_like(x)
        _fused_hardsigmoid_hardtanh[grid_ew](x, intermediate, total_elements, BLOCK_SIZE=BLOCK_SIZE_EW)

        BLOCK_N = triton.next_power_of_2(N)
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        _logsumexp_dim1[(M,)](intermediate, out, M, N, BLOCK_N=BLOCK_N)

        return out
