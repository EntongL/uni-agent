import torch
import triton
import triton.language as tl


@triton.jit
def _square_median_kernel(X, Out, N, BLOCK_N: tl.constexpr, CHUNK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('inf'))
    sq = x * x

    # For each element, count how many elements are strictly less, and how many
    # are <=, by summing over chunks to keep the comparison tile small.
    less = tl.zeros([BLOCK_N], dtype=tl.int32)
    leq = tl.zeros([BLOCK_N], dtype=tl.int32)
    for start in tl.range(0, N, CHUNK):
        c_offs = start + tl.arange(0, CHUNK)
        c_mask = c_offs < N
        col = tl.load(X + row * N + c_offs, mask=c_mask, other=float('inf'))
        col_sq = col * col
        less += tl.sum((sq[:, None] > col_sq[None, :]).to(tl.int32), axis=1)
        leq += tl.sum((sq[:, None] >= col_sq[None, :]).to(tl.int32), axis=1)

    k = N // 2  # 64
    # kth smallest (1-indexed k): less < k and leq >= k
    is_kth = (less < k) & (leq >= k)
    is_k1th = (less < k + 1) & (leq >= k + 1)
    kth_val = tl.min(tl.where(is_kth, sq, float('inf')))
    k1th_val = tl.min(tl.where(is_k1th, sq, float('inf')))
    median = (kth_val + k1th_val) * 0.5
    tl.store(Out + row, median)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, 1), dtype=x.dtype, device=x.device)
        _square_median_kernel[(M,)](x, out, N, BLOCK_N=N, CHUNK=32)
        return out
