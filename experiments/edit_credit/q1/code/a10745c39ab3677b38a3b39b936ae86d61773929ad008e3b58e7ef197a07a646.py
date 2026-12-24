import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_topk_kernel(
    x_ptr,
    out_ptr,
    N,
    K,
    TOPK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    # torch.triu pads the masked (below-diagonal) entries with 0.0 on this
    # platform, so the masked values participate in topk as 0.0. Reproduce that
    # by filling masked entries with 0.0 instead of -inf.
    vals = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)

    # triu with diagonal offset K: element (row, col) is kept when col >= row + K.
    keep = (offs >= (row + K)) & mask
    vals = tl.where(keep, vals, 0.0)

    # Select the top TOPK values (descending) by repeated argmax.
    for t in tl.static_range(TOPK):
        m = tl.max(vals)
        idx = tl.argmax(vals, axis=0)
        tl.store(out_ptr + row * TOPK + t, m)
        vals = tl.where(offs == idx, float("-inf"), vals)


class ModelNew(nn.Module):
    def __init__(self, input_size, k, topk, batch_size):
        super().__init__()
        self.k = k
        self.topk = topk
        self.batch_size = batch_size

    def forward(self, x):
        batch, N = x.shape
        out = torch.empty((batch, self.topk), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _triu_topk_kernel[(batch,)](
            x,
            out,
            N,
            self.k,
            self.topk,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
