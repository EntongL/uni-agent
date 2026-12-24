import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_kernel(x_ptr, y_ptr,
                         C, H, W, Hs, Ws, SF,
                         CPERP: tl.constexpr, BLOCK_M: tl.constexpr):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)

    h0 = pid0 * BLOCK_M
    h1 = h0 + tl.arange(0, BLOCK_M)
    hmask = h1 < Hs
    idx_in = h1 // SF
    wrow = pid1 * SF + tl.arange(0, SF)

    for cb in tl.range(0, C, CPERP):
        offs_c = cb + tl.arange(0, CPERP)
        cmask = offs_c < C
        c2d = offs_c[None, :]
        # src[b, c, ih, iw] contiguous in iw
        src = x_ptr + (c2d * W * Ws)[:, None] + (idx_in * Ws)[None, :] + wrow[None, :]
        vals = tl.load(src, mask=hmask[None, :] & cmask[:, None])
        neg = -vals
        # dst[b, c, oh, ow] contiguous in ow
        dst = y_ptr + (c2d * Hs * Ws)[:, None] + (h1 * Ws)[None, :] + wrow[None, :]
        tl.store(dst, neg, mask=hmask[None, :] & cmask[:, None])


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = int(scale_factor)
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        SF = self.scale_factor
        Hs = H * SF
        Ws = W * SF
        y = torch.empty((B, C, Hs, Ws), device=x.device, dtype=x.dtype)

        CPERP = max(1, triton.next_power_of_2(C))
        BLOCK_M = 16

        for b in range(B):
            xb = x[b]
            yb = y[b]
            grid = (triton.cdiv(Hs, BLOCK_M), Ws // SF)
            _upsample_neg_kernel[grid](xb, yb, C, H, W, Hs, Ws, SF,
                                       CPERP, BLOCK_M=BLOCK_M)
        return y
