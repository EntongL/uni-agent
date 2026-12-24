import torch
import triton
import triton.language as tl


@triton.jit
def _row_sort_kernel(
    x_ptr,
    out_ptr,
    N,
    stride_rm,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    base = x_ptr + row * stride_rm
    # pad lane with +inf so padded indices never win a "less" comparison and
    # never get selected as a finite value in pass B (their rank is out of range).
    vals = tl.load(base + offs, mask=mask, other=float("inf"))

    obase = out_ptr + row * stride_rm

    # O(N) live memory only: ranks is a single [BLOCK_N] int vector.
    # Pass A: rank_i = #k (v_k < v_i) + #k (v_k == v_i and k < i)
    ranks = tl.zeros([BLOCK_N], dtype=tl.int32)
    for i in tl.range(0, BLOCK_N):
        # scalar v_i : max over lanes of (v_i at lane i, -inf elsewhere)
        vi = tl.max(tl.where(offs == i, vals, float("-inf")))
        pred = ((vals < vi) | ((vals == vi) & (offs < i))) & (offs < N) & (i < N)
        ri = tl.sum(pred.to(tl.int32))
        ranks = tl.where(offs == i, ri, ranks)

    # Pass B: out[j] = unique finite vals[i] with ranks[i] == j
    for j in tl.range(0, BLOCK_N):
        hit = (ranks == j) & (offs < N) & (j < N)
        oj = tl.max(tl.where(hit, vals, float("-inf")))
        tl.store(obase + j, oj, mask=(j < N))


class ModelNew(torch.nn.Module):
    def __init__(self, dim, weight_shape):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _row_sort_kernel[(M,)](x, out, N, x.stride(0), BLOCK_N=BLOCK_N)
        return out
