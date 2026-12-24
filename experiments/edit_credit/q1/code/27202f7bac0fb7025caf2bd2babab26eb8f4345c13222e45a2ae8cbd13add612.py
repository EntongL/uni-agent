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

    # rank_i = (# elements strictly less than x_i) + 0.5 * (# equal to x_i)
    # Computed with a 2-D comparison matrix reduced over the column axis.
    vi = tl.where(mask[:, None], v[:, None], float('-inf'))
    vj = tl.where(mask[None, :], v[None, :], float('-inf'))
    less = tl.sum(tl.cast(vj < vi, tl.float32), axis=1)
    eq = tl.sum(tl.cast(vj == vi, tl.float32), axis=1)
    rank = less + 0.5 * eq

    r = N // 2
    lower = tl.sum(tl.where((rank == r - 1) & mask, v, 0.0))
    upper = tl.sum(tl.where((rank == r) & mask, v, 0.0))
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
