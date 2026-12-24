import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_dim0_partial(Xp, m1p, m2p, R, M, MROW, R0, M0, RBLK, MBLOCK):
    r0 = tl.program_id(0)
    rblk = R0 + r0 * RBLK
    for c in range(0, M):
        off_m = tl.arange(0, MROW)
        off_r = tl.arange(0, RBLK)
        idx = rblk[None, :] * M + (c * M0 + off_m[:, None])
        mask = (off_r[None, :] < (R - rblk)) & (off_m[:, None] < M)
        xv = tl.load(Xp + idx, mask=mask, other=0.0)
        s1 = tl.sum(xv, 0)
        s2 = tl.sum(xv * xv, 0)
        tl.store(m1p + (c * M0 + off_m), s1, mask=(off_m < M))
        tl.store(m2p + (c * M0 + off_m), s2, mask=(off_m < M))


@triton.jit
def _std_dim0_finalize(m1p, m2p, Op, M, MROW, R, M0):
    off_m = tl.arange(0, MROW)
    mmask = (off_m < M)
    m1 = tl.load(m1p + off_m, mask=mmask, other=0.0)
    m2 = tl.load(m2p + off_m, mask=mmask, other=0.0)
    var = tl.maximum(m2 / R - m1 * m1 / (R * R), 0.0)
    st = tl.sqrt(var)
    tl.store(Op + off_m, tl.sin(st), mask=mmask)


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
        x2 = x.reshape(-1, -1)
        R, M = x2.shape
        dev = x.device
        op_shape = (M,) if self.dim == 0 else (R,)
        N = op_shape[0]
        OP = torch.empty(op_shape, dtype=x.dtype, device=dev)
        f64 = torch.float64

        if self.dim == 0:
            RBLK = max(1, min(128, R))
            MBLOCK = max(1, min(64, M))
            R0 = _ceil_div(RBLK, 32) * 32
            M0 = _ceil_div(MBLOCK, 32) * 32
            NPROG = _ceil_div(R, RBLK)
            MROW = M0
            NCOL = M0
            m1p = torch.empty((NPROG, M0), dtype=f64, device=dev)
            m2p = torch.empty((NPROG, M0), dtype=f64, device=dev)
            _std_dim0_partial[(NPROG,)](
                x2, m1p, m2p, R, M, MROW, R0, M0, RBLK, MBLOCK,
                num_warps=4, num_stages=2,
            )
            _std_dim0_finalize[(1,)](
                m1p, m2p, OP, M, MROW, R, M0,
                num_warps=1, num_stages=1,
            )
        else:
            MBLOCK = max(1, min(128, R))
            NBLK = max(1, min(64, M))
            M0 = _ceil_div(MBLOCK, 32) * 32
            N0 = _ceil_div(NBLK, 32) * 32
            NPROG = _ceil_div(M, NBLK)
            MROW = M0
            NCOL = N0
            m1p = torch.empty((M, N0), dtype=f64, device=dev)
            m2p = torch.empty((M, N0), dtype=f64, device=dev)
            _std_dim1_partial[(NPROG,)](
                x2, m1p, m2p, M, R, NCOL, M0, N0, MBLOCK, NBLK,
                num_warps=4, num_stages=2,
            )
            _std_dim1_finalize[(1,)](
                m1p, m2p, OP, M, R, NCOL, M0, N0,
                num_warps=1, num_stages=1,
            )
        return OP.view(op_shape)


Model = ModelNew
