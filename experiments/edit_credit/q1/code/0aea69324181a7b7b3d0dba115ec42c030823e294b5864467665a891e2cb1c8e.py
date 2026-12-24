import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr,
                         M, N,
                         BLOCK_SIZE: tl.constexpr):
    # Reference operator: nn.Tanh() then nn.Softmax(dim=1), applied row-wise.
    row = tl.program_id(0)
    base = x_ptr + row * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # 1) tanh activation on every element of the row.
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    x = tl.math.tanh(x)

    # 2) stable softmax along dim=1 (the loaded row).
    x_max = tl.max(x, 0)
    exp_x = tl.exp(x - x_max)
    denom = tl.sum(exp_x, 0)
    out = exp_x / denom

    tl.store(out_ptr + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)

        BLOCK_SIZE = triton.next_power_of_2(N)
        _tanh_softmax_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
