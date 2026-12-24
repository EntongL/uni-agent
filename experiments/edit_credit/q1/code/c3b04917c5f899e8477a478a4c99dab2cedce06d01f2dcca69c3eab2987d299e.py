import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_topk_kernel(
    X,
    Out,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    N: tl.constexpr,
    NEG_INF,
):
    row = tl.program_id(0)
    cols = tl.arange(0, N)

    # k-th diagonal upper-triangular mask: keep col >= row + K
    mask = cols >= (row + K)
    x = tl.load(X + row * N + cols, mask=mask, other=NEG_INF)

    # rank[c] = number of visible elements strictly greater than x[c].
    # Ties are broken by column index so the selection is deterministic.
    # Top-k elements are exactly those with rank < TOPK.
    gt = x[None, :] > x[:, None]
    tie = (x[None, :] == x[:, None]) & (cols[None, :] < cols[:, None])
    rank = tl.sum((gt | tie).to(tl.int32), axis=1)

    keep = rank < TOPK
    # Select the j-th kept element (j = 0..TOPK-1) in descending value order.
    j = tl.arange(0, N)
    selected = tl.sum(tl.where(keep[:, None] & (j[None, :] == rank[:, None]), x[:, None], 0.0), axis=1)

    out_idx = tl.arange(0, N)
    tl.store(
        Out + row * TOPK + out_idx,
        selected,
        mask=out_idx < TOPK,
    )


class ModelNew(nn.Module):
    def __init__(self, input_size, k, topk, batch_size):
        super().__init__()
        self.input_size = input_size
        self.k = k
        self.topk = topk
        self.batch_size = batch_size

    def forward(self, x):
        out = torch.empty(
            (x.shape[0], self.topk), device=x.device, dtype=x.dtype
        )
        N = self.input_size
        NEG_INF = torch.finfo(x.dtype).min
        grid = (x.shape[0],)
        _triu_topk_kernel[grid](
            x,
            out,
            self.k,
            self.topk,
            N,
            NEG_INF,
            num_warps=4,
        )
        return out
