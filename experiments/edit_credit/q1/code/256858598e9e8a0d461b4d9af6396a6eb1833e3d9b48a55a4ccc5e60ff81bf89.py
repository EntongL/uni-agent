import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tn_kernel(
    x_ptr, out_ptr,
    B, S, D,
    p,
    NB: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_s = tl.arange(0, S)            # [S] pow2
    offs_b = tl.arange(0, NB)           # [NB] pow2, >= B
    offs_d = tl.arange(0, D)            # [D] pow2
    m = offs_b < B

    # ---- (1) TRANSPOSE: out[s, b, d] = x[b, s, d] ---------------------------
    # 3D canonical load of x[b, s, d]; reshape flat; contiguous 1D store.
    xv = tl.load(x_ptr + offs_s[:, None, None] * (B * D)
                 + offs_b[None, :, None] * D
                 + offs_d[None, None, :],
                 mask=(offs_s[:, None, None] < S) & (offs_b[None, :, None] < B)
                      & (offs_d[None, None, :] < D),
                 other=0.0)
    yflat = tl.reshape(xv, (S * NB * D,))
    ci = tl.arange(0, S * NB * D)
    tl.store(out_ptr + ci, yflat, mask=ci < S * B * D)

    # ---- (2) NORMALIZE: out[s, b, d] /= Lp norm over b ----------------------
    for s in tl.static_range(S):
        for d in tl.static_range(D):
            base = s * D + d
            b = tl.arange(0, NB)
            mm = b < B
            v = tl.load(out_ptr + base + b, mask=mm, other=0.0).to(tl.float32)
            if p == 1.0:
                ss = tl.sum(tl.abs(v))
            elif p == 2.0:
                ss = tl.sqrt(tl.sum(v * v))
            else:
                ss = tl.sum(tl.abs(v))
            den = tl.where(ss == 0.0, 1.0, ss)
            vv = (v / den).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + base + b, vv, mask=mm)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = float(p)

    def forward(self, x):
        B, S, D = x.shape
        out = torch.empty((S, B, D), dtype=x.dtype, device=x.device)

        nb = 1
        while nb < B:
            nb *= 2

        grid = (S, D)
        _tn_kernel[grid](x, out, B, S, D, self.p, NB=nb)
        return out
