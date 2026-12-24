import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softmax_kernel(
    X_ptr,
    Y_ptr,
    n_rows,
    seq_len,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < seq_len

    base = X_ptr + row * seq_len
    x = tl.load(base + offs, mask=mask, other=0.0)

    # cumulative sum along the sequence (column) dimension within this row tile
    x_cum = tl.cumsum(x, 0)

    # numerical-stable softmax along dim 1
    # masked-out lanes must not influence max/sum; set them to -inf for max,
    # and exp(-inf)=0 contributes nothing to the sum.
    neg_inf = float("-inf")
    x_cum_m = tl.where(mask, x_cum, neg_inf)
    m = tl.max(x_cum_m, 0)
    e = tl.exp(x_cum_m - m)
    # ensure masked lanes contribute 0 to the denominator
    e = tl.where(mask, e, 0.0)
    denom = tl.sum(e, 0)
    y = e / denom

    yb = Y_ptr + row * seq_len
    tl.store(yb + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_rows, seq_len = x.shape
        y = torch.empty_like(x)

        BLOCK_SIZE = triton.next_power_of_2(seq_len)
        # guard against absurd block sizes; sequence dims here are small
        if BLOCK_SIZE < 16:
            BLOCK_SIZE = 16

        _cumsum_softmax_kernel[(n_rows,)](
            x,
            y,
            n_rows,
            seq_len,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
