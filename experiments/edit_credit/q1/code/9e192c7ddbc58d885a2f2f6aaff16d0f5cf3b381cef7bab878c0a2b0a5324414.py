import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_lpnorm_kernel(Xp, Op, B, S, D, PNORM: tl.constexpr,
                             BLOCK_B: tl.constexpr, BLOCK_S: tl.constexpr):
    # Reference operator (forward(x)):
    #     y = torch.transpose(x, 0, 1)          # (B,S,D) -> (S,B,D),  y[s,b,d] = x[b,s,d]
    #     y = F.normalize(y, p=p, dim=0)         # normalize over the leading (batch) axis
    # i.e.  y[s,b,d] = x[b,s,d] / ( sum_{b'} |x[b',s,d]|^p )^(1/p)
    #
    # One program handles a fixed s and a (BLOCK_B, BLOCK_S) tile of (b, d), so the whole
    # normalize axis (b) is in registers and reduced along it.  The batch loop below
    # computes the Lp norm per (s, d) column; pass 2 transposes, divides and stores.

    pid_s = tl.program_id(0)
    pid_d = tl.program_id(1)

    d0 = pid_d * BLOCK_S
    db = tl.arange(0, BLOCK_B)
    ds = d0 + tl.arange(0, BLOCK_S)

    db_mask = db < B
    ds_mask = ds < D

    # --- Lp norm over the batch axis, accumulated per column d (fixed s) ---
    denom = tl.zeros((BLOCK_S,), dtype=Xp.dtype.element_ty)
    for bb in tl.range(0, B):
        xb = tl.load(Xp + (bb * S + pid_s) * D + ds, mask=ds_mask, other=0.0)
        if PNORM == 0:                       # p == 1.0
            denom += tl.abs(xb)
        else:                                # p == 2.0
            denom += xb * xb
    if PNORM != 0:
        denom = tl.sqrt(denom)
    denom = tl.where(denom > 0.0, denom, 1.0)

    # --- transpose + divide + store ---
    base = Xp + db[:, None] * (S * D) + pid_s * D + ds[None, :]
    m2d = db_mask[:, None] & ds_mask[None, :]
    x = tl.load(base, mask=m2d, other=0.0)
    out = x / denom[None, :]
    obase = Op + pid_s * (B * D) + db[:, None] * D + ds[None, :]
    tl.store(obase, out, mask=m2d)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        B, S, D = x.shape
        p = float(self.p)
        pnorm = 0 if abs(p - 1.0) < 1e-9 else 1
        out = torch.empty((S, B, D), device=x.device, dtype=x.dtype)

        BLOCK_B = max(triton.next_power_of_2(B), 1)
        BLOCK_S = max(triton.next_power_of_2(D), 1)
        grid = (S, triton.cdiv(D, BLOCK_S))
        _transpose_lpnorm_kernel[grid](x, out, B, S, D, pnorm, BLOCK_B, BLOCK_S)
        return out
