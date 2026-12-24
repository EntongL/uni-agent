import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tn_kernel(
    x_ptr, out_ptr,
    B, S, D,
    p,
    BS: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_s = pid_s * BS + tl.arange(0, BS)      # [BS]
    offs_b = tl.arange(0, B)                    # [B]
    offs_d = pid_d * D + tl.arange(0, D)        # [D]

    ms = offs_s[:, None, None]                  # [BS,1,1]
    mb = offs_b[None, :, None]                  # [1,B,1]
    md = offs_d[None, None, :]                  # [1,1,D]
    msk = (ms < S) & (mb < B) & (md < D)        # [BS,B,D]

    # ---- (1) TRANSPOSE: out[s, b, d] = x[b, s, d] ---------------------------
    # Canonical 3D load of x[b, s, d] (b-major); reshape [B,S] then flat for a
    # contiguous 1D store (no tl.trans -> no trans-order ambiguity).
    xv = tl.load(x_ptr + ms * (B * D) + mb * D + md, mask=msk, other=0.0)
    y = tl.reshape(tl.reshape(xv, (BS, B, D)), (BS, B * D))   # y[s, b*D+d]
    yflat = tl.reshape(y, (BS * B * D,))
    cidx = tl.arange(0, BS * B * D)
    tl.store(out_ptr + cidx, yflat, mask=cidx < BS * B * D)

    # ---- (2) NORMALIZE: out[s, b, d] /= Lp norm over b ----------------------
    # norm[s, d] = (sum_b |x[b, s, d]|^p)^(1/p); masked 1D column load.
    for d in tl.static_range(D):
        for s in tl.static_range(BS):
            sidx = pid_s * BS + s
            if sidx < S:
                base = sidx * D + (pid_d * D + d)
                b = tl.arange(0, B)
                m = b < B
                v = tl.load(out_ptr + base + b, mask=m, other=0.0).to(tl.float32)
                if p == 1.0:
                    ss = tl.sum(tl.abs(v))
                elif p == 2.0:
                    ss = tl.sqrt(tl.sum(v * v))
                else:
                    ss = tl.sum(tl.abs(v))
                den = tl.where(ss == 0.0, 1.0, ss)
                vv = (v / den).to(out_ptr.dtype.element_ty)
                tl.store(out_ptr + base + b, vv, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = float(p)

    def forward(self, x):
        B, S, D = x.shape
        out = torch.empty((S, B, D), dtype=x.dtype, device=x.device)

        # BS: power-of-two tile over S, dividing S so each s-tile is complete
        # (no per-element S masking needed on the contiguous store path).
        bs = 1
        while bs < S:
            bs *= 2
        if S % bs != 0:
            while bs > 1 and S % bs != 0:
                bs //= 2

        grid = (S // bs, D // D)
        _tn_kernel[grid](x, out, B, S, D, self.p, BS=bs)
        return out
