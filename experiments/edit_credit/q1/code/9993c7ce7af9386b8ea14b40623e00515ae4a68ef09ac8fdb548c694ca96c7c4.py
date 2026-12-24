import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_ln_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   B, H, W, C,
                   Hp, Wp,
                   eps,
                   CP,
                   BC: tl.constexpr,
                   BH: tl.constexpr):
    b = tl.program_id(0)
    h0 = tl.program_id(1)
    w = tl.program_id(2)

    c = tl.arange(0, BC)
    hh = tl.arange(0, BH)

    # explicit 2D broadcast masks (this toolchain needs mask rank == index rank)
    valid_h2 = ((h0 + hh) < H)[:, None]
    valid_w2 = tl.full((BH, 1), w < W, tl.int1)
    valid_c2 = (c < C)[None, :]
    mask2 = valid_h2 & valid_w2 & valid_c2

    valid_h = (h0 + hh) < H            # [BH]
    valid_w = w < W                    # scalar
    valid_c = c < C                    # [BC]

    # source coords in x (B, C, H, W)
    src_h = (h0 + hh)[:, None]                      # [BH,1]
    wcol = tl.full((BH, 1), w, tl.int32)            # [BH,1]
    cc = c[None, :]                                 # [1,BC]

    # x strides: (C*H*W, H*W, W, 1)
    x_base = b * (C * H * W)
    src_idx = x_base + cc * (H * W) + src_h * W + wcol   # [BH,BC]

    xv = tl.load(x_ptr + src_idx, mask=mask2, other=0.0)

    # LayerNorm over C axis (axis 1 of (BH, BC)); padding cols are 0 and masked.
    m = tl.sum(tl.where(mask2, xv, 0.0), 1) / C
    xc = tl.where(mask2, xv - m[:, None], 0.0)
    var = tl.sum(tl.where(mask2, xc * xc, 0.0), 1) / C
    rstd = tl.rsqrt(var + eps)

    wt = tl.load(w_ptr + c, mask=valid_c, other=0.0)
    bt = tl.load(b_ptr + c, mask=valid_c, other=0.0)

    y = xc * rstd[:, None] * wt[None, :] + bt[None, :]
    y = tl.where(mask2, y, 0.0)

    # out contiguous (B, Hp, Wp, CP)
    out_idx = ((b * Hp + (h0 + hh))[:, None] * Wp
               + tl.full((BH, 1), w, tl.int32)) * CP + c[None, :]
    out_mask2 = valid_h2 & valid_c2
    tl.store(out_ptr + out_idx, y, mask=out_mask2)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = padding
        self.eps = 1e-5
        self.register_buffer("ln_weight", torch.ones(num_channels, dtype=torch.float32))
        self.register_buffer("ln_bias", torch.zeros(num_channels, dtype=torch.float32))
        self.register_buffer("ln_mean", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("ln_var", torch.zeros(1, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        pl, pr, pt, pb = self.padding
        Hp = pt + pb
        Wp = pl + pr

        CP = ((C + 7) // 8) * 8
        CP = max(CP, 8)
        BH = 8

        # contiguous (B, Hp, Wp, CP)
        out = torch.empty((B, Hp, Wp, CP), dtype=x.dtype, device=x.device)

        grid = (B, triton.cdiv(H, BH), Wp)
        _pad_ln_kernel[grid](
            x, self.ln_weight, self.ln_bias, out,
            B, H, W, C,
            Hp, Wp,
            self.eps,
            CP,
            BC=CP,
            BH=BH,
        )

        # reshape to (B, Hp, Wp, C) then permute to (B, C, Hp, Wp)
        y = out[..., :C].permute(0, 3, 1, 2)
        return y.contiguous()
