import math
import torch
import torch.nn as nn
import triton
import triton.language as tl

__all__ = ["ModelNew"]

_FP16_EXP_MIN = float("-6.7100816733810746E+1")
_FP16_EXP_MAX = float("5.1157885289989848E+1")


def _as_2d(t, ndim, rows):
    """Fold trailing axes into one dim. 1-D [rows]->[rows,1]; >2D rows*prod->[-1]."""
    if ndim == 1:
        return t.reshape(rows, 1)
    if ndim > 2:
        return t.reshape(rows, -1)
    return t


def _repack_rows(t, r2):
    """[R,K] f32 real plane -> [N, K] where N=R*2 and row 2i = orig[i], row 2i+1 = orig[i+R].
    r2=R/2. 1D K=1 -> identity copy; multi-col contiguous reshape (C-contig)."""
    if t.shape[-1] == 1:
        return t
    return t.reshape(2, r2, t.shape[-1]).permute(0, 2, 1).reshape(2 * r2, t.shape[-1])


@triton.jit
def _abs_exp_re_k_kernel(PRE, PO, OUT,
                         N, M, Mf,
                         ROWS_A, ROWS_B, COLS_A, COLS_B,
                         RE0, RE1, IM0, IM1,
                         BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs = tl.arange(0, BLOCK_SIZE)
    base = pid_m * BLOCK_SIZE
    mask_m = m < M
    m0 = tl.minimum(m, Mf - 1)
    for k in tl.range(0, M):
        i = base + k
        i_cl = tl.minimum(i, N - 1)
        i2c = i_cl // 2
        odd = (i_cl % 2).to(tl.int32)
        col = (offs + k) % M
        r = (offs + k) // M
        re = tl.load(PRE + i_cl * M + col)
        im = tl.load(PIM + i_cl * M + col)
        mag = tl.sqrt(re * re + im * im)
        mag = tl.where(mag < _FP16_EXP_MIN, _FP16_EXP_MIN, mag)
        mag = tl.where(mag > _FP16_EXP_MAX, _FP16_EXP_MAX, mag)
        v = tl.exp(mag)
        colout = (offs + k) % Mf
        rowout = (offs + k) // Mf
        tl.store(OUT + rowout * Mf + colout, v)


@triton.jit
def _abs_exp_full_kernel(PRE, PO, OUT, N, Nf, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = m < N
    i = tl.minimum(m, N - 1)
    i2c = i // 2
    odd = (i % 2).to(tl.int32)
    re = tl.load(PRE + i2c * 2 + 0, mask=mask, other=0.0)
    im = tl.load(PIM + i2c * 2 + 1, mask=mask, other=0.0)
    mag = tl.sqrt(re * re + im * im)
    mag = tl.where(mag < _FP16_EXP_MIN, _FP16_EXP_MIN, mag)
    mag = tl.where(mag > _FP16_EXP_MAX, _FP16_EXP_MAX, mag)
    tl.store(OUT + m, tl.exp(mag), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        dt = x.dtype
        N = int(x.numel())
        out_dt = torch.float32
        out = torch.empty(N, dtype=out_dt, device=dev)
        if N == 0:
            return out.reshape(x.shape)
        xcont = x.contiguous()
        N2 = N // 2
        RE0 = xcont[..., 0]
        RE1 = xcont[..., 1]
        IM0 = RE0.mT
        IM1 = RE1.mT
        PRE = torch.empty((N, N2), dtype=torch.float32, device=dev)
        PO = torch.empty((N, N2), dtype=torch.float32, device=dev)
        PIM = torch.empty((N, N2), dtype=torch.float32, device=dev)
        if N2 > 1:
            _stage_kernel[(1,)](xcont, PRE, PIM, N, N2, BLOCK_SIZE=triton.next_power_of_2(N2))
        elif N2 == 1:
            _stage_k1_kernel[(1,)](xcont, PRE, PIM, N)
        _abs_exp_full_kernel[(triton.cdiv(N, 128),)](PRE, PO, PIM, out, N, N2, BLOCK_SIZE=128)
        return out.reshape(x.shape)


def _stage_kernel_stub():  # never called; real staging below via python
    pass
