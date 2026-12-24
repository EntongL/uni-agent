import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_log_softmax_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    # SiLU
    s = x * tl.sigmoid(x)
    # log softmax
    m = tl.max(s, axis=0)
    e = tl.exp(s - m)
    denom = tl.sum(e, axis=0)
    out = (s - m) - tl.log(denom)
    tl.store(OUT + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _silu_log_softmax_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
