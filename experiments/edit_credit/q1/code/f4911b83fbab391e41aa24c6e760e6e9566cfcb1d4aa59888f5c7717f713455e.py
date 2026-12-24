import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_sig_exact_kernel(XP, OP, total_i, BPC, n_blk_c, BLOCK_T: tl.constexpr, BLOCK_I: tl.constexpr):
    pid0 = tl.program_id(0)
    r_i0 = tl.program_id(1)
    cblk = tl.load(BPC + pid0)
    n_blk_i = tl.load(n_blk_c + pid0)
    offs_t = tl.arange(0, BLOCK_T)[:, None]
    offs_i = tl.arange(0, BLOCK_I)[None, :]
    base_r = tl.load(R0B + pid0)
    r_in_blk = tl.load(RIB + pid0 + offs_t[:, 0])
    r_g = base_r + r_in_blk
    rowg2d = r_g[:, None] * total_i + offs_i
    mrow = (offs_t[:, None] < BPC) & (offs_i[None, :] < n_blk_i)
    xb = tl.load(XP + rowg2d, mask=mrow)
    cv = tl.ceil(xb)
    sig = tl.exp(-cv)
    tl.store(OP + rowg2d, sig, mask=mrow)


_RIB_TOK = None


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        if not x.is_contiguous():
            x = x.contiguous()
        if x.dim() == 0:
            x2d = x.reshape(1, 1)
        elif x.dim() == 1:
            x2d = x.reshape(1, x.shape[0])
        elif x.dim() == 2:
            x2d = x
        else:
            r0 = int(torch.prod(x.shape[0:-1]).item())
            x2d = x.reshape(r0, x.shape[-1])
        r0 = x2d.shape[0]
        N = int(x2d.shape[1])
        total_i = int(N)
        out = torch.empty_like(x2d)
        oflat = out.reshape(-1)
        if total_i == 0:
            return oflat.view(x.shape)
        if r0 <= 0:
            return oflat.view(x.shape)
        if r0 * total_i == 1:
            oflat[0] = _scalar_cstep(x2d[0, 0].to(torch.float32))
            return oflat.view(x.shape)
        _ceil_sig_dense[(min(r0, 256),)](x2d, out, r0, N, BLOCK_R=16,
                                          tl_extra1=0, tl_extra2=0, tl_extra3=0, tl_extra4=0)
        return oflat.view(x.shape)


@triton.jit
def _ceil_sig_dense(X2D, O2D, R0c, Nc, BLOCK_R: tl.constexpr, tl_extra1, tl_extra2, tl_extra3, tl_extra4):
    pid0 = tl.program_id(0)
    rows = pid0 * BLOCK_R + tl.arange(0, BLOCK_R)
    rowmask = rows < R0c
    N2 = (Nc + 31) // 32 * 32
    for ci in tl.range(0, N2, 32):
        cols = ci + tl.arange(0, 32)
        colmask = cols < Nc
        m2 = rowmask[:, None] & colmask[None, :]
        xv = tl.load(X2D + rows[:, None] * Nc + cols[None, :], mask=m2)
        cv = tl.ceil(xv)
        sig = tl.exp(-cv)
        tl.store(O2D + rows[:, None] * Nc + cols[None, :], sig, mask=m2)


def _scalar_cstep(sv):
    cv = torch.ceil(sv)
    return torch.exp(-cv)


def _unused_legacy():
    global _RIB_TOK
    _RIB_TOK = None
