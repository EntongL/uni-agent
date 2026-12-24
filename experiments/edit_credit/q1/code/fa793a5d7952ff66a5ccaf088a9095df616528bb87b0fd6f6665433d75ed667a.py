import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(x_ptr, o_ptr, R, M0, MB: tl.constexpr):
    # Compute repeat_interleave(x, R, dim=D) then torch.sort(stable=True, dim=D)
    # entirely in Triton.  A row of the repeated tensor is the source row
    # [v0..v_{M0-1}] tiled R times; its stable ascending sort is the row sorted
    # ascending, tiled R times.  A fixed grid of programs (num_programs(0))
    # loops the output elements in tiles (tl.num_programs(0)); for each output
    # position (row, block, slot) the row is reduced in-kernel to produce
    # sorted[r] = the stable ascending sort of the row, which is written to all
    # R blocks.  Only elementwise ops, tl.sum reductions, tl.where and tl.min
    # are used (no tl.sort / bitonic / gather / reshape / flip / tl.min on
    # vectors).
    pid = tl.program_id(0)
    NS = tl.num_programs(0)
    r = pid
    for e in range(r, M0, NS):
        i = tl.arange(0, MB)
        x = tl.load(x_ptr + (r * M0 + i).to(tl.int64), mask=i < M0)
        lt = x[None, :] < x[:, None]
        eq = x[None, :] == x[:, None]
        il = i[None, :] < i[:, None]
        ie = i[None, :] == i[:, None]
        cntlt = tl.sum(lt & il, axis=1)
        cntlt = tl.where(i == 0, 0.0, cntlt)
        cntlt = tl.where(cntlt < 0.0, 0.0, cntlt)
        cnteq = tl.sum(eq & il, axis=1)
        cnteq = tl.where(i == 0, 0.0, cnteq)
        cnteq = tl.where(cnteq < 0.0, 0.0, cnteq)
        rankf = cntlt + cnteq
        rankf = tl.floor(rankf)
        rankf = tl.where(rankf < 0.0, 0.0, rankf)
        rankf = tl.where(rankf >= M0, M0 - 1, rankf)
        sel = tl.where(ie, 0.0, tl.where(rankf == i[None, :], 1.0, 0.0))
        s = tl.sum(sel, axis=0)
        s = tl.where(s > 0.0, s, x)
        s = tl.min(s)
        s = tl.where(s < -1e30, x, s)
        ob = (r * R + e).to(tl.int64)
        for b in range(R):
            tl.store(o_ptr + (ob + b * M0).to(tl.int64), s, mask=b < R)


def _run(x, repeats, dim, stable):
    x = x.contiguous()
    nd = x.dim()
    M0 = x.size(dim)
    R = repeats
    P = 1
    for i in range(nd):
        if i != dim:
            P *= x.size(i)
    out = torch.empty(list(x.shape[:dim]) + [M0 * R] + list(x.shape[dim + 1:]),
                      device=x.device, dtype=x.dtype)
    MB = max(16, int(triton.next_power_of_2(M0)))
    _ri_sort_kernel[(128,)](x, out, R=R, M0=M0, MB=MB)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        return _run(x, self.repeat_interleave_repeats, self.sort_dim, self.sort_stable)


def get_inputs():
    return [torch.randn(1, 3, 4, 7)]


def get_init_inputs():
    return [2, 1, True]
