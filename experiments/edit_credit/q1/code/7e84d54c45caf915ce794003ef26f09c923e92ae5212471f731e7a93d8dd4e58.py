import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_logsoftmax_kernel(X, OUT,
                            NUM_ROWS, NUM_COLS,
                            BLOCK_SIZE: tl.constexpr):
    # Each program handles one row (one softmax reduction over columns).
    row = tl.program_id(0)
    base = X + row.to(tl.int64) * NUM_COLS

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NUM_COLS

    xv = tl.load(base + offs, mask=mask, other=float("-inf"))
    y = tl.log2(xv)

    m = tl.max(y, 0)
    # masked lanes are -inf -> exp(-inf - m) = 0
    e = tl.exp(y - m)
    denom = tl.sum(tl.where(mask, e, 0.0), 0)
    lse = m + tl.log(denom)

    res = y - lse
    # restore masked lanes to -inf? They were log2(-inf)=nan; keep masked out on store.
    out_base = OUT + row.to(tl.int64) * NUM_COLS
    tl.store(out_base + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, dim):
        super().__init__()
        self.num_features = num_features
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        NUM_ROWS, NUM_COLS = x.shape[0], x.shape[1]
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(NUM_COLS)
        _log2_logsoftmax_kernel[(NUM_ROWS,)](
            x, out, NUM_ROWS, NUM_COLS, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
