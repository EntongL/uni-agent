import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softmax_kernel(X, Out, seq_len, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < seq_len
    base = X + row * seq_len
    x = tl.load(base + offs, mask=mask, other=0.0)  # shape [BLOCK]

    # inclusive cumsum[i] = sum_{j<=i} x[j], computed via a lower-triangular mask.
    # Fully explicit; does not rely on tl.cumsum scan semantics.
    i = offs[:, None]  # [BLOCK, 1]
    j = offs[None, :]  # [1, BLOCK]
    tri = (j <= i) & (j < seq_len)  # [BLOCK, BLOCK]
    xt = tl.broadcast_to(x[None, :], (BLOCK_SIZE, BLOCK_SIZE))  # [BLOCK, BLOCK], each row = x
    xt = tl.where(tri, xt, 0.0)
    cs = tl.sum(xt, 1)  # [BLOCK] inclusive cumsum

    # softmax along the row over valid positions
    cs_valid = tl.where(mask, cs, float("-inf"))
    mx = tl.max(cs_valid, 0)
    e = tl.exp(cs_valid - mx)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    res = e / s
    tl.store(Out + row * seq_len + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size, seq_len = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(seq_len)
        _cumsum_softmax_kernel[(batch_size,)](x, out, seq_len, BLOCK_SIZE=BLOCK_SIZE)
        return out
