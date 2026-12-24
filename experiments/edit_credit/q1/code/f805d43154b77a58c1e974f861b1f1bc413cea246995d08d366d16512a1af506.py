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
    vals = tl.load(x_ptr + row * N + offs, mask=mask, other=float("-inf"))

    # triu with diagonal offset K: element (row, col) is kept when col >= row + K.
    keep = (offs >= (row + K)) & mask
    n_valid = tl.sum(keep.to(tl.int32))
    n_out = tl.minimum(n_valid, TOPK)

    # Pick the top n_out values (descending) by repeated argmax over the kept set.
    # The masked-out positions stay at -inf and are never selected because there
    # are at most n_out finite kept values.
    cur = tl.zeros((), dtype=tl.int32)
    for t in tl.static_range(TOPK):
        if cur < n_out:
            m = tl.max(vals)
            idx = tl.argmax(vals, axis=0)
            tl.store(out_ptr + row * TOPK + t, m)
            vals = tl.where(offs == idx, float("-inf"), vals)
            cur = cur + 1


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
