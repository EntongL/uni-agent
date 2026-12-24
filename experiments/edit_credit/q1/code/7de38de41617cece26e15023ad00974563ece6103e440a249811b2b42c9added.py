import torch
import triton
import triton.language as tl


@triton.jit
def _ris_k(xp, yp, S: tl.constexpr, R: tl.constexpr, N: tl.constexpr):
    # Faithful torch.repeat_interleave(x, R, dim=D) then torch.sort(stable=True) along D.
    # The sorted axis D is the contiguous last axis of each row of length N = S*R.
    #   y[m, n] = x[m, n // R]   (gather index n // R < S, always in-bounds)
    #   y[m, :] = stable_sort(y[m, :])
    m = tl.program_id(0)
    base = m * N
    n = tl.arange(0, N)
    v = tl.load(xp + base + (n // R) * S)
    v64 = v.to(tl.float64)
    # rank_j = #{i < j : v_i < v_j} + #{i < j : v_i == v_j}   (stable ascending)
    lt = tl.where((n[:, None] < n[None, :]) & (v64[:, None] < v64[None, :]), 1, 0)
    eq = tl.where((n[:, None] < n[None, :]) & (v64[:, None] == v64[None, :]), 1, 0)
    rank = (tl.sum(lt, 0) + tl.sum(eq, 0)).to(tl.int32)
    tl.store(yp + base + rank, v)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        R = self.repeat_interleave_repeats
        D = self.sort_dim
        x = x.contiguous()
        S = x.shape[D]
        N = S * R
        x2 = x.view(-1, S)
        M = x2.shape[0]
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        _ris_k[(M,)](x2, y, S=S, R=R, N=N)
        out_shape = list(x.shape)
        out_shape[D] = N
        return y.view(out_shape)
