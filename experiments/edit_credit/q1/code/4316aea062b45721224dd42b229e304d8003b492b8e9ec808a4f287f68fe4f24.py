import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_topk_kernel(
    x_ptr,
    out_ptr,
    k,
    topk,
    N,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One program per row. Apply the triu(k) mask, then keep the `topk`
    # largest values in descending order (matching torch.topk sorted=True).
    row = tl.program_id(0)

    # --- Load the row and apply the upper-triangular (offset k) mask ---
    col = tl.arange(0, BLOCK_N)
    mask = col < N
    xv = tl.load(x_ptr + row * N + col, mask=mask, other=float("-inf"))
    keep = (col >= k) & mask
    xv = tl.where(keep, xv, float("-inf"))

    # --- Partial selection: find the `topk` largest values in descending order ---
    # acc holds the currently selected (sorted descending) values.
    acc = tl.zeros([BLOCK_K], dtype=xv.dtype)
    for kk in range(0, topk):
        # current k-th largest
        cur = tl.max(xv)
        acc = tl.where(tl.arange(0, BLOCK_K) == kk, cur, acc)
        # exclude the value we just picked (its first occurrence) to allow ties
        xv = tl.where(xv == cur, float("-inf"), xv)

    # --- Store the result row ---
    out = tl.zeros([BLOCK_K], dtype=xv.dtype)
    for kk in range(0, topk):
        out = tl.where(tl.arange(0, BLOCK_K) == kk, tl.max(acc), out)
    ocol = tl.arange(0, BLOCK_K)
    tl.store(out_ptr + row * topk + ocol, out, mask=ocol < topk)


def _triu_topk(x, k, topk):
    batch_size, N = x.shape
    out = torch.empty((batch_size, topk), dtype=x.dtype, device=x.device)
    BLOCK_N = triton.next_power_of_2(max(N, 1))
    BLOCK_K = triton.next_power_of_2(max(topk, 1))
    grid = (batch_size,)
    _triu_topk_kernel[grid](
        x, out, k, topk, N, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, input_size, k, topk, batch_size):
        super(ModelNew, self).__init__()
        self.k = int(k)
        self.topk = int(topk)
        self.batch_size = int(batch_size)

    def forward(self, x):
        return _triu_topk(x, self.k, self.topk)
