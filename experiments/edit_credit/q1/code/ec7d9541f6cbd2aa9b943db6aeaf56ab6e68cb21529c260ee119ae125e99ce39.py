import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_row_kernel(
    X, Y,
    M, N,
    clamp_val,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X + row * N + offs, mask=mask, other=float("-inf"))
    # clamp to [-clamp_val, clamp_val]
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)

    # numerically stable softmax
    m = tl.max(x, axis=0)
    p = tl.exp(x - m)
    denom = tl.sum(p, axis=0)
    y = p / denom

    tl.store(Y + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        assert self.softmax_dim == 1, "kernel supports softmax along dim 1"
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_softmax_row_kernel[(M,)](
            x, y,
            M, N,
            self.clamp_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
