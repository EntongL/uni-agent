import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    clamp_val,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * N
    out_base = out_ptr + row * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)

    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    denom = tl.sum(exp_x, axis=0)
    out = exp_x / denom

    tl.store(out_base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        assert self.softmax_dim == 1
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_softmax_kernel[(M,)](
            x,
            out,
            M,
            N,
            self.clamp_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
