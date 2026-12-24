import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_log_softmax_kernel(X, Out,
                             ROWS, COLS,
                             BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * COLS

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < COLS
    x = tl.load(base + offs, mask=mask)

    # SiLU(x) = x * sigmoid(x)
    sig = tl.sigmoid(x)
    s = x * sig
    s = tl.where(mask, s, float('-inf'))

    # log_softmax over dim=1 (the row)
    m = tl.max(s, 0)
    e = tl.exp(s - m)
    lse = m + tl.log(tl.sum(e, 0))
    out = s - lse

    tl.store(Out + row * COLS + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        R, C = x.shape
        BLOCK_SIZE = triton.next_power_of_2(C)
        _silu_log_softmax_kernel[(R,)](x, out, R, C, BLOCK_SIZE=BLOCK_SIZE)
        return out
