import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    X, O,
    C, H, W, HOUT, WOUT,
    pad_t, pad_l,
    TOT, num_tiles,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base = pid * (BLOCK_SIZE * num_tiles)
    for t in range(num_tiles):
        ooff = base + t * BLOCK_SIZE + offs
        in_tot = ooff < TOT

        flat = tl.load(O + ooff, mask=in_tot, other=0)
        b = flat // (C * HOUT * WOUT)
        rem = flat - b * (C * HOUT * WOUT)
        c = rem // (HOUT * WOUT)
        rem2 = rem - c * (HOUT * WOUT)
        h = rem2 // WOUT
        w = rem2 - h * WOUT

        hsrc = h - pad_t
        wsrc = w - pad_l
        inrow = (hsrc >= 0) & (hsrc < H)
        incol = (wsrc >= 0) & (wsrc < W)
        valid = in_tot & inrow & incol

        src = b * (C * H * W) + c * (H * W) + hsrc * W + wsrc
        x = tl.load(X + src, mask=valid, other=0.0)
        s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
        s = tl.where(valid, s, 0.0)

        tl.store(O + ooff, s, mask=in_tot)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        N, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self.value
        HOUT = H + pad_t + pad_b
        WOUT = W + pad_l + pad_r
        TOT = N * C * HOUT * WOUT
        o = torch.empty((N, C, HOUT, WOUT), device=x.device, dtype=x.dtype)

        NPROG = 256
        BLOCK_SIZE = 1024
        num_tiles = triton.cdiv(TOT, NPROG * BLOCK_SIZE)
        grid = (NPROG,)
        _pad_sign_kernel[grid](
            x, o,
            C, H, W, HOUT, WOUT,
            pad_t, pad_l,
            TOT, num_tiles,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return o
