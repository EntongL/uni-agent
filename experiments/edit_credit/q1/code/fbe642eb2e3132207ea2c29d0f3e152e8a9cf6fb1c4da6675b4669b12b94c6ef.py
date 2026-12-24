import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_logsoftmax_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float("-inf"))

    # SiLU: x * sigmoid(x)
    sig = tl.sigmoid(x)
    h = x * sig

    m = tl.max(h, 0)
    e = tl.exp(h - m)
    s = tl.sum(e, 0)
    logsumexp = m + tl.log(s)

    out = h - logsumexp
    tl.store(OUT + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _silu_logsoftmax_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
