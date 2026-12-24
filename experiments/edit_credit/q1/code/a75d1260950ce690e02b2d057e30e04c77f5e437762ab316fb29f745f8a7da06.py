import torch
import triton
import triton.language as tl


@triton.jit
def _square_median_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('inf'))
    sq = x * x
    sorted_sq = tl.sort(sq)
    k = N // 2  # 64
    kth_val = tl.sum(tl.where(offs == k - 1, sorted_sq, 0.0))
    k1th_val = tl.sum(tl.where(offs == k, sorted_sq, 0.0))
    median = (kth_val + k1th_val) * 0.5
    tl.store(Out + row, median)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, 1), dtype=x.dtype, device=x.device)
        _square_median_kernel[(M,)](x, out, N, BLOCK_N=N)
        return out
