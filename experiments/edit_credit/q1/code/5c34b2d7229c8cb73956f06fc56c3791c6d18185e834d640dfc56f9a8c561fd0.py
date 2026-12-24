import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    Ht, Wt,
    PAD_T, PAD_L,
    BLOCK_SIZE: tl.constexpr,
):
    # 1D linear kernel over the flat output tensor (N, C, Ht, Wt).
    start = tl.program_id(0) * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    total = N * C * Ht * Wt
    valid = offs < total

    # decompose flat out index into (n, c, h, w)
    w = offs % Wt
    t = offs // Wt          # index over N*C*Ht
    h = t % Ht
    u = t // Ht             # index over N*C
    c = u % C
    n = u // C

    # source coords (may be out of range -> pad)
    h_in = h - PAD_T
    w_in = w - PAD_L
    src_valid = (h_in >= 0) & (h_in < H) & (w_in >= 0) & (w_in < W)

    # clamp source coords so the (masked) load stays in-bounds
    hc = tl.where(src_valid, h_in, 0)
    wc = tl.where(src_valid, w_in, 0)
    x_off = ((n * C + c) * H + hc) * W + wc

    xval = tl.load(x_ptr + x_off, mask=src_valid, other=0.0)

    # sign: -1, 0, +1 ; force pad positions to exactly 0.0
    pos = tl.where(xval > 0, 1.0, 0.0)
    neg = tl.where(xval < 0, -1.0, 0.0)
    s = pos + neg
    s = tl.where(src_valid, s, 0.0)
    s = s.to(out_ptr.dtype.element_ty)

    tl.store(out_ptr + offs, s, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        N, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self.value  # F.pad: (left, right, top, bottom)
        Ht = H + pad_t + pad_b
        Wt = W + pad_l + pad_r
        out = torch.empty((N, C, Ht, Wt), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        total = N * C * Ht * Wt
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _pad_sign_kernel[grid](
            x, out,
            N, C, H, W,
            Ht, Wt,
            pad_t, pad_l,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
