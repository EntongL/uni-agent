import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask)
    x_max = tl.max(x, 0)
    # Stable softmax in log2 space to avoid underflow on the NPU.
    # exp(y) == exp2(y * log2(e)), with log2(e) as a float literal.
    LOG2E: tl.constexpr = 1.4426950408889634
    e = tl.exp2((x - x_max) * LOG2E)
    s = tl.sum(e, 0)
    p = e / s
    r = tl.exp2(p * LOG2E)
    tl.store(out_ptr + row * N + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_exp_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
