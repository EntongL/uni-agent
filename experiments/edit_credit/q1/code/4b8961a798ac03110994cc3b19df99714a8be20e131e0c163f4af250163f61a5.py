import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = pid_b * N + offs
    x = tl.load(x_ptr + base, mask=mask, other=0.0)
    x = tl.where(mask, x, 0.0)
    # mish(x) = x * tanh(softplus(x))
    softplus = tl.log(1.0 + tl.exp(x))
    mish = x * tl.math.tanh(softplus)
    tl.store(out_ptr + base, mish, mask=mask)


@triton.jit
def _avgpool_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid_out = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs = pid_out * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (N // 2)
    idx = pid_b * N + offs * 2
    x0 = tl.load(x_ptr + idx, mask=mask, other=0.0)
    x1 = tl.load(x_ptr + idx + 1, mask=mask, other=0.0)
    avg = (x0 + x1) * 0.5
    obase = pid_b * (N // 2) + offs
    tl.store(out_ptr + obase, avg, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        dev = x.device
        mish = torch.empty_like(x)
        out = torch.empty((B, N // 2), device=dev, dtype=x.dtype)

        BLOCK_MISH = 256
        grid_mish = (triton.cdiv(N, BLOCK_MISH), B)
        _mish_kernel[grid_mish](x, mish, N, BLOCK_SIZE=BLOCK_MISH)

        BLOCK_POOL = 64
        grid_pool = (triton.cdiv(N // 2, BLOCK_POOL), B)
        _avgpool_kernel[grid_pool](mish, out, N, BLOCK_SIZE=BLOCK_POOL)

        return out
