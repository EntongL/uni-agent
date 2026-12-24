import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    v = tl.load(base + offs, mask=mask, other=float('inf'))

    # Rank of every element via pairwise comparison (fully vectorized).
    #   rank_i = (# elements strictly less than x_i) + 0.5*(# equal to x_i)
    # For distinct values the ranks are 0..N-1 and the two middle elements
    # (even N) sit at ranks N/2 - 1 and N/2.  Their average is the median,
    # matching torch.median.
    vi = tl.where(mask[:, None], v[:, None], float('-inf'))
    vj = tl.where(mask[None, :], v[None, :], float('-inf'))
    less = (vj < vi).to(tl.float32)
    eq = (vj == vi).to(tl.float32)
    rank = tl.sum(less, axis=1) + 0.5 * tl.sum(eq, axis=1)

    r = N // 2
    lower = tl.where((rank == r - 1) & mask, v, 0.0).sum()
    upper = tl.where((rank == r) & mask, v, 0.0).sum()
    med = (lower + upper) * 0.5
    res = tl.math.tanh(med)
    tl.store(out_ptr + row, res)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        B, N = x.shape
        x = x.contiguous()
        out = torch.empty((B,), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _median_tanh_kernel[(B,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
