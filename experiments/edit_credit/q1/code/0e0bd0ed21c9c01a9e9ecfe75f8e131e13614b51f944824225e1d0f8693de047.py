import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_ln_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   B, H, W, C,
                   Hpad, Wpad,
                   eps,
                   C_pad,
                   BLOCK_C: tl.constexpr,
                   BLOCK_H: tl.constexpr):
    b = tl.program_id(0)
    h0 = tl.program_id(1)
    w = tl.program_id(2)

    c = tl.arange(0, C_pad)
    hh = tl.arange(0, BLOCK_H)

    valid_h = (h0 + hh) < H
    valid_w = (w + 0) < W
    valid_c = c < C

    valid_in = valid_h & valid_w & valid_c

    # source coords in x (B, C, H, W)
    src_h = (h0 + hh)[:, None] - Hpad
    src_w = (w + 0) - Wpad
    cc = c[None, :]

    # x strides: (C*H*W, H*W, W, 1)
    x_base = b * (C * H * W)
    src_idx = x_base + cc * (H * W) + src_h * W + src_w

    mask = valid_in
    xv = tl.load(x_ptr + src_idx, mask=mask, other=0.0)

    # LayerNorm over C axis (axis 1 of (BLOCK_H, C_pad)); padding cols are 0 and masked.
    m = tl.sum(tl.where(mask, xv, 0.0), 1) / C
    xc = tl.where(mask, xv - m[:, None], 0.0)
    var = tl.sum(tl.where(mask, xc * xc, 0.0), 1) / C
    rstd = tl.rsqrt(var + eps)

    wt = tl.load(w_ptr + c, mask=valid_c, other=0.0)
    bt = tl.load(b_ptr + c, mask=valid_c, other=0.0)

    y = xc * rstd[:, None] * wt[None, :] + bt[None, :]
    y = tl.where(mask, y, 0.0)

    # out contiguous (B, Hpad, Wpad, C_pad)
    out_idx = ((b * Hpad + (h0 + hh))[:, None] * Wpad + (w + 0)) * C_pad + c[None, :]
    out_mask = valid_h & valid_c
    tl.store(out_ptr + out_idx, y, mask=out_mask)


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
        Hpad_l, Wpad_r, Hpad_t, Wpad_b = self.padding
        Hpad = Hpad_t + Hpad_b
        Wpad = Wpad_r + Wpad_l

        C_pad = ((C + 7) // 8) * 8
        C_pad = max(C_pad, 8)
        BLOCK_H = 8

        # contiguous (B, Hpad, Wpad, C_pad)
        out = torch.empty((B, Hpad, Wpad, C_pad), dtype=x.dtype, device=x.device)

        grid = (B, triton.cdiv(H, BLOCK_H), Wpad)
        _pad_ln_kernel[grid](
            x, self.ln_weight, self.ln_bias, out,
            B, H, W, C,
            Hpad_t, Wpad_l,
            self.eps,
            C_pad,
            C_pad=C_pad,
            BLOCK_H=BLOCK_H,
        )

        # reshape to (B, Hpad, Wpad, C) then permute to (B, C, Hpad, Wpad)
        y = out[..., :C].permute(0, 3, 1, 2)
        return y.contiguous()
