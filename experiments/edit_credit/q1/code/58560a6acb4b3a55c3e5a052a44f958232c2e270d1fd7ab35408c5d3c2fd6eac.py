import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_dim0_partial(Xp, m1p, m2p, N, R, MROW, R0, M0, RBLK, MBLOCK):
    r0 = tl.program_id(0)
    rblk = R0 + r0 * RBLK
    for c in range(0, N):
        off_m = tl.arange(0, MROW)
        off_r = tl.arange(0, RBLK)
        idx = rblk[None, :] * M0 + (c * M0 + off_m[:, None])
        mask = (off_r[None, :] < (R - rblk)) & (off_m[:, None] < M0)
        xv = tl.load(Xp + idx, mask=mask, other=0.0)
        s1 = tl.sum(xv, 0)
        s2 = tl.sum(xv * xv, 0)
        tl.store(m1p + (r0 * M0 + off_m), s1, mask=(off_m < M0))
        tl.store(m2p + (r0 * M0 + off_m), s2, mask=(off_m < M0))


@triton.jit
def _std_dim0_finalize(m1p, m2p, Op, N, R, NPROG, MROW, M0):
    off_n = tl.arange(0, MROW)
    nmask = (off_n < N)
    s1 = tl.zeros((MROW,), dtype=m1p.dtype.element_ty)
    s2 = tl.zeros((MROW,), dtype=m2p.dtype.element_ty)
    for r0 in range(0, NPROG):
        s1 += tl.load(m1p + (r0 * M0 + off_n), mask=nmask, other=0.0)
        s2 += tl.load(m2p + (r0 * M0 + off_n), mask=nmask, other=0.0)
    var = tl.maximum(s2 / R - s1 * s1 / (R * R), 0.0)
    st = tl.sqrt(var)
    tl.store(Op + off_n, tl.sin(st), mask=nmask)


@triton.jit
def _std_dim1_partial(Xp, m1p, m2p, M, N, NCOL, M0, N0, MBLOCK, NBLK):
    m0 = tl.program_id(0)
    mblk = M0 + m0 * MBLOCK
    for r in range(0, M):
        off_n = tl.arange(0, NCOL)
        off_m = tl.arange(0, MBLOCK)
        idx = (mblk + off_m)[None, :] * N + (r * N0 + off_n[:, None])
        mask = (off_m[None, :] < (M - mblk)) & (off_n[:, None] < N)
        xv = tl.load(Xp + idx, mask=mask, other=0.0)
        s1 = tl.sum(xv, 1)
        s2 = tl.sum(xv * xv, 1)
        tl.store(m1p + (r * N0 + off_n), s1, mask=(off_n < N))
        tl.store(m2p + (r * N0 + off_n), s2, mask=(off_n < N))


@triton.jit
def _std_dim1_finalize(m1p, m2p, Op, M, N, NCOL, M0, N0):
    off_n = tl.arange(0, NCOL)
    nmask = (off_n < N)
    m1 = tl.load(m1p + off_n, mask=nmask, other=0.0)
    m2 = tl.load(m2p + off_n, mask=nmask, other=0.0)
    var = tl.maximum(m2 / M - m1 * m1 / (M * M), 0.0)
    st = tl.sqrt(var)
    tl.store(Op + off_n, tl.sin(st), mask=nmask)


def _ceil_div(a, b):
    return (a + b - 1) // b


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        f64 = torch.float64
        if self.dim == 0:
            R, N = x.shape
            M0 = _ceil_div(N, 32) * 32
            RBLK = max(1, min(128, R))
            NPROG = _ceil_div(R, RBLK)
            OP = torch.empty((N,), dtype=x.dtype, device=dev)
            m1p = torch.empty((NPROG, M0), dtype=f64, device=dev)
            m2p = torch.empty((NPROG, M0), dtype=f64, device=dev)
            _std_dim0_partial[(NPROG,)](
                x, m1p, m2p, N, R, M0, 0, M0, RBLK, M0,
                num_warps=4, num_stages=2,
            )
            _std_dim0_finalize[(1,)](
                m1p, m2p, OP, N, R, NPROG, M0, M0,
                num_warps=1, num_stages=1,
            )
            return OP
        else:
            R, N = x.shape
            M0 = _ceil_div(R, 32) * 32
            NBLK = max(1, min(64, N))
            N0 = _ceil_div(NBLK, 32) * 32
            NPROG = _ceil_div(N, NBLK)
            OP = torch.empty((R,), dtype=x.dtype, device=dev)
            m1p = torch.empty((R, N0), dtype=f64, device=dev)
            m2p = torch.empty((R, N0), dtype=f64, device=dev)
            _std_dim1_partial[(NPROG,)](
                x, m1p, m2p, R, N, N0, M0, N0, 128, NBLK,
                num_warps=4, num_stages=2,
            )
            _std_dim1_finalize[(1,)](
                m1p, m2p, OP, R, N, N0, M0, N0,
                num_warps=1, num_stages=1,
            )
            return OP
