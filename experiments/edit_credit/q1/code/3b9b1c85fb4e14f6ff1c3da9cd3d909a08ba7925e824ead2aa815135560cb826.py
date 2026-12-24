import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_rsqrt_kernel(
    x_ptr,          # (B, C, H, W) contiguous
    out_ptr,        # (B, C*PH*PW, 1)
    C, H, W,
    PH, PW,         # patch size (ints)
    Hp, Wp,         # number of patches along H, W
    CPHQ: tl.constexpr,   # C * PH * PW
    PHC: tl.constexpr,    # PH constexpr
    PWC: tl.constexpr,    # PW constexpr
    HPC: tl.constexpr,    # Hp constexpr
    WPC: tl.constexpr,    # Wp constexpr
    WC: tl.constexpr,     # W constexpr
    HC: tl.constexpr,     # H constexpr
    CC: tl.constexpr,     # C constexpr
    BQ,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0)
    # pid encodes (n, c, ph, pw): pid = ((n*C + c)*PH + ph)*PW + pw
    pw = pid % PWC
    tmp = pid // PWC
    ph = tmp % PHC
    nc = tmp // PHC          # n*C + c
    c = nc % CC
    n = nc // CC

    # base offset of x[n, c, 0, 0]
    base = ((n * CC + c) * HC + 0) * WC + 0

    # 2D index tiles over (hb, wb)
    hb = tl.arange(0, HPC)
    wb = tl.arange(0, WPC)
    # rows = hb*PH + ph ; cols = wb*PW + pw
    row_off = (hb * PHC + ph) * WC          # (HPC,)
    col_off = (wb * PWC + pw)               # (WPC,)
    offs = base + row_off[:, None] + col_off[None, :]   # (HPC, WPC)

    mask_h = (hb < HPC)[:, None]
    mask_w = (wb < WPC)[None, :]
    mask = mask_h & mask_w

    xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
    ss = tl.sum(xv * xv, axis=0)
    ss = tl.sum(ss, axis=0)   # scalar over both axes

    val = tl.rsqrt(ss + EPS)

    # out index: n*(C*PHQ) + k + 0 ; k = c*PH*PW + ph*PW + pw
    k = c * (PHC * PWC) + ph * PWC + pw
    out_idx = n * CPHQ + k
    tl.store(out_ptr + out_idx, val)


class ModelNew(nn.Module):
    def __init__(self, patch_size):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, x):
        PH, PW = self.patch_size
        B, C, H, W = x.shape
        Hp = H // PH
        Wp = W // PW
        CPHQ = C * PH * PW
        out = torch.empty((B, CPHQ, 1), device=x.device, dtype=x.dtype)

        x = x.contiguous()

        total = B * C * PH * PW
        # Each program handles one (n, c, ph, pw). Grid = total programs.
        _unfold_rsqrt_kernel[(total,)](
            x, out,
            C, H, W,
            PH, PW,
            Hp, Wp,
            CPHQ=CPHQ,
            PHC=PH, PWC=PW,
            HPC=Hp, WPC=Wp,
            WC=W, HC=H, CC=C,
            BQ=B,
            EPS=1e-8,
        )
        return out
