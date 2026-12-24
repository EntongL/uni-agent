import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_log_softmax_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = X + row * N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))

    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    neg_x = tl.exp(-x)
    silu = x / (1.0 + neg_x)

    # log_softmax over the row
    m = tl.max(silu, axis=0)
    exp_shifted = tl.exp(silu - m)
    s = tl.sum(exp_shifted, axis=0)
    out = silu - m - tl.log(s)

    out_base = OUT + row * N
    tl.store(out_base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)

        BLOCK_SIZE = triton.next_power_of_2(N)
        _silu_log_softmax_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
