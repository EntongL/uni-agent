import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softmax_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = X + row * N + offs
    x = tl.load(base, mask=mask, other=0.0)

    # zero out masked positions to not pollute cumsum
    x = tl.where(mask, x, 0.0)

    # inclusive cumsum along the row
    cs = tl.cumsum(x, 0)

    # softmax over the row (only valid positions matter for max/sum since masked exp terms)
    m = tl.max(cs, 0)
    e = tl.exp(cs - m)
    # zero masked contributions to sum
    e = tl.where(mask, e, 0.0)
    denom = tl.sum(e, 0)
    res = e / denom

    out_base = OUT + row * N + offs
    tl.store(out_base, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size, seq_length = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(seq_length)
        _cumsum_softmax_kernel[(batch_size,)](x, out, seq_length, BLOCK_SIZE=BLOCK_SIZE)
        return out
