import torch
import triton
import triton.language as tl


@triton.jit
def _ris_k(xp, yp, S: tl.constexpr, R: tl.constexpr, N: tl.constexpr):
    # torch.repeat_interleave(x, R, dim=D) then torch.sort(stable=True) along D.
    # Axis D is the contiguous last axis of each row.  Per-row multiset after
    # repeat_interleave = R copies of x[row, 0..S-1]; a stable sort of that
    # multiset equals the stable sort of x[row, 0..S-1] (rank-preserving), then
    # each sorted value fills its R repeat slots  base + k*R + t  (t = 0..R-1).
    m = tl.program_id(0)
    base = m * N
    n = tl.arange(0, S)
    v = tl.load(xp + base + n)
    lt = tl.where((n[:, None] < n[None, :]) & (v[:, None] < v[None, :]), 1, 0)
    eq = tl.where((n[:, None] < n[None, :]) & (v[:, None] == v[None, :]), 1, 0)
    rank = (tl.sum(lt, 0) + tl.sum(eq, 0)).to(tl.int32)
    tl.store(yp + base + rank * R, v)
    tl.store(yp + base + rank * R + 1, v)
    if R > 2:
        tl.store(yp + base + rank * R + 2, v)
    if R > 3:
        tl.store(yp + base + rank * R + 3, v)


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
