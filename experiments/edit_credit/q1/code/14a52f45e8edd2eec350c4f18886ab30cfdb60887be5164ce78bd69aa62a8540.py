import torch
import triton
import triton.language as tl


@triton.jit
def _std_div_d0_kernel(
    x_ptr,
    M,
    n_cols,
    UNBIASED,
    BM: tl.constexpr,
    NPROG: tl.constexpr,
    TILE_C: tl.constexpr,
    TILE_R: tl.constexpr,
):
    pid0 = tl.program_id(0)
    j0 = pid0 * TILE_C
    ccols = tl.cdiv(n_cols, TILE_C)
    jcols = j0 + tl.arange(0, TILE_C)
    jj = jcols % n_cols
    cmask = jcols < n_cols
    moffs = tl.arange(0, TILE_R)
    rcols = moffs % M
    rmask = moffs < M
    x2d = x_ptr + jj[None, :] * M + rcols[:, None]
    sel = cmask[None, :] & rmask[:, None]
    xtile = tl.load(x2d, mask=sel, other=0.0)
    cnt = tl.sum(tl.where(sel, 1.0, 0.0), 0)
    mean = tl.sum(xtile, 0) / cnt
    dev = tl.where(sel, xtile - mean[None, :], 0.0)
    m2 = tl.sum(dev * dev, 0)
    d = cnt - 1.0 if UNBIASED else cnt
    std = tl.sqrt(m2 / d)
    rs = tl.where(cnt > 0.0, 1.0 / std, 0.0)
    tl.store(x2d, xtile * rs[None, :], mask=cmask[None, :])


@triton.jit
def _std_div_d1_kernel(
    x_ptr,
    M,
    n_rows,
    UNBIASED,
    BM: tl.constexpr,
    NPROG: tl.constexpr,
    TILE_R: tl.constexpr,
    TILE_C: tl.constexpr,
):
    pid0 = tl.program_id(0)
    r0 = pid0 * TILE_R
    crows = tl.cdiv(n_rows, TILE_R)
    rrows = r0 + tl.arange(0, TILE_R)
    rr = rrows % n_rows
    rmask = rrows < n_rows
    coffs = tl.arange(0, TILE_C)
    ccols = coffs % M
    cmask = coffs < M
    x2d = x_ptr + rr[:, None] * M + ccols[None, :]
    sel = rmask[:, None] & cmask[None, :]
    xtile = tl.load(x2d, mask=sel, other=0.0)
    cnt = tl.sum(tl.where(sel, 1.0, 0.0), 1)
    mean = tl.sum(xtile, 1) / cnt
    dev = tl.where(sel, xtile - mean[:, None], 0.0)
    m2 = tl.sum(dev * dev, 1)
    d = cnt - 1.0 if UNBIASED else cnt
    std = tl.sqrt(m2 / d)
    rs = tl.where(cnt > 0.0, 1.0 / std, 0.0)
    tl.store(x2d, xtile * rs[:, None], mask=cmask[None, :])


def _launch(x2d, M, N, dim, unbiased):
    fp = x2d
    if dim == 0:
        n_cols = N
        TILE_C = 1
        TILE_R = triton.next_power_of_2(max(1, M))
        NPROG = max(1, triton.cdiv(n_cols, TILE_C))
        while NPROG > 65535:
            TILE_C *= 2
            NPROG = triton.cdiv(n_cols, TILE_C)
        _std_div_d0_kernel[(NPROG,)](
            fp, M, n_cols, bool(unbiased), TILE_R, NPROG, TILE_C, TILE_R)
    else:
        n_rows = M
        TILE_R = 1
        TILE_C = triton.next_power_of_2(max(1, N))
        NPROG = max(1, triton.cdiv(n_rows, TILE_R))
        while NPROG > 65535:
            TILE_R *= 2
            NPROG = triton.cdiv(n_rows, TILE_R)
        _std_div_d1_kernel[(NPROG,)](
            fp, M, n_rows, bool(unbiased), TILE_C, NPROG, TILE_R, TILE_C)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        xf = x.float()
        orig_shape = xf.shape
        if self.dim is None:
            xf2d = xf.reshape(orig_shape[0], -1)
            dim = 1
            M = orig_shape[0]
            N = xf2d.shape[1]
        elif xf.dim() == 2:
            xf2d = xf
            dim = self.dim
            M = xf2d.shape[0]
            N = xf2d.shape[1]
        else:
            xf2d = xf.reshape(xf.shape[0], -1)
            dim = 0 if self.dim == 0 else 1
            M = xf2d.shape[0]
            N = xf2d.shape[1]
        out = xf2d.clone()
        _launch(out, M, N, dim, self.unbiased)
        return out.view(orig_shape)
