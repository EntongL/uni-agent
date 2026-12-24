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

    # torch.median for even N returns the element at sorted index N//2 - 1,
    # i.e. the (N//2)-th smallest value (1-indexed).
    k = N // 2  # 64
    is_kth = (less < k) & (leq >= k)
    val = tl.min(tl.where(is_kth, sq, float('inf')))
    tl.store(Out + row, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, 1), dtype=x.dtype, device=x.device)
        _square_median_kernel[(M,)](x, out, N, BLOCK_N=N, CHUNK=32)
        return out
