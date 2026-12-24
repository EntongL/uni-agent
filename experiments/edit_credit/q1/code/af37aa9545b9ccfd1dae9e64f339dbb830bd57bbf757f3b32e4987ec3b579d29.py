import torch
import triton
import triton.language as tl


@triton.jit
def _d0_kernel(x_ptr, M, UNBIASED,
               TR: tl.constexpr, TC: tl.constexpr):
    j0 = tl.program_id(0) * TC
    jcols = j0 + tl.arange(0, TC)
    jj = jcols % M
    cmask = jcols < M
    roffs = tl.arange(0, TR)
    rcols = roffs % M
    rmask = roffs < M
    base = x_ptr + jj[None, :] * M + rcols[:, None]
    sel = cmask[None, :] & rmask[:, None]
    xtile = tl.load(base, mask=sel, other=0.0)
    cnt = tl.sum(tl.where(sel, 1.0, 0.0), 1)
    mean = tl.sum(xtile, 1) / cnt
    dev = tl.where(sel, xtile - mean[None, :], 0.0)
    m2 = tl.sum(dev * dev, 1)
    d = cnt - 1.0 if UNBIASED else cnt
    std = tl.sqrt(m2 / d)
    rs = tl.where(cnt > 0.0, 1.0 / std, 0.0)
    tl.store(base, xtile * rs[None, :], mask=cmask[None, :])


@triton.jit
def _d1_kernel(x_ptr, N, UNBIASED,
               TR: tl.constexpr, TC: tl.constexpr):
    r0 = tl.program_id(0) * TR
    rrows = r0 + tl.arange(0, TR)
    rr = rrows % N
    rmask = rrows < N
    coffs = tl.arange(0, TC)
    ccols = coffs % N
    cmask = coffs < N
    base = x_ptr + rr[:, None] * N + ccols[None, :]
    sel = rmask[:, None] & cmask[None, :]
    xtile = tl.load(base, mask=sel, other=0.0)
    cnt = tl.sum(tl.where(sel, 1.0, 0.0), 1)
    mean = tl.sum(xtile, 1) / cnt
    dev = tl.where(sel, xtile - mean[None, :], 0.0)
    m2 = tl.sum(dev * dev, 1)
    d = cnt - 1.0 if UNBIASED else cnt
    std = tl.sqrt(m2 / d)
    rs = tl.where(cnt > 0.0, 1.0 / std, 0.0)
    tl.store(base, xtile * rs[None, :], mask=cmask[None, :])


def _launch(xf, dim, unbiased):
    M = xf.shape[0]
    N = xf.shape[1]
    if dim == 0:
        TR = triton.next_power_of_2(max(1, M))
        tc = 1
        prog = max(1, triton.cdiv(N, tc))
        while prog > 65535:
            tc *= 2
            prog = triton.cdiv(N, tc)
        _d0_kernel[(prog,)](xf, M, bool(unbiased), TR, tc)
    else:
        TR = triton.next_power_of_2(max(1, N))
        tr = 1
        prog = max(1, triton.cdiv(M, tr))
        while prog > 65535:
            tr *= 2
            prog = triton.cdiv(M, tr)
        _d1_kernel[(prog,)](xf, N, bool(unbiased), tr, TR)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        xf = x.float()
        nd = xf.dim()
        if nd == 1:
            xf2d = xf.reshape(1, -1)
            dim = 0 if self.dim in (0, -1) else 1
        elif nd == 2:
            xf2d = xf
            dim = self.dim
        else:
            xf2d = xf.reshape(xf.shape[0], -1)
            dim = 0 if self.dim in (0, -nd) else 1
        if dim < 0:
            dim += 2
        if self.dim is None:
            dim = 1
        dim = 0 if dim == 0 else 1
        out = xf2d
        _launch(out, dim, self.unbiased)
        return out.view_as(x) if x.dim() != 2 else out
