import torch
import triton
import triton.language as tl


@triton.jit
def _ris_k(xp, yp, S, R, D: tl.constexpr):
    # each program sorts one row of S values along the sorted dim (dim D)
    # after torch.repeat_interleave(x, R, dim=D): y[r, i] = x[r, i // R]
    row = tl.program_id(0)
    base = row * S
    offs = tl.arange(0, S)
    v = tl.load(xp + base + offs // R)  # broadcasted repeat_interleave, in-bounds
    v = v.to(tl.float64)
    # stable ascending sort: rank_i = #{j < i : v_j < v_i} + #{j < i : v_j == v_i}
    #   = sum_j (j < i) & (v_j < v_i)  +  sum_j (j < i) & (v_j == v_i)
    lt = tl.where((offs[None, :] < offs[:, None]) & (v[None, :] < v[:, None]), 1, 0)
    eq = tl.where((offs[None, :] < offs[:, None]) & (v[None, :] == v[:, None]), 1, 0)
    rank = (tl.sum(lt, 1) + tl.sum(eq, 1)).to(tl.int32)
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
        nd = x.dim()
        shape = list(x.shape)
        S = shape[D]
        n_rows = 1
        for k in range(nd):
            if k != D:
                n_rows *= shape[k]
        y = torch.empty_like(x)
        _ris_k[(n_rows,)](x, y, S, R, D=D)
        return y
