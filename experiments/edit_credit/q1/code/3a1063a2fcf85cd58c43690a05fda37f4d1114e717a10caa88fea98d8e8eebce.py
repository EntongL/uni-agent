import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(X, Out,
                       L, LOUT,
                       XSD, XSR, OSD, OSR,
                       LO, Cc,
                       BLOCK_L: tl.constexpr):
    r = tl.program_id(0)
    b = r // Cc
    c = r - b * Cc
    col_start = tl.program_id(1) * BLOCK_L
    off_l = col_start + tl.arange(0, BLOCK_L)
    sx_l = off_l - LO
    src_mask = (sx_l >= 0) & (sx_l < L)
    x_addr = b * XSD + c * XSR + sx_l
    xv = tl.load(X + x_addr, mask=src_mask, other=0.0)
    xv = tl.maximum(xv, 0.0)
    out_mask = (off_l >= 0) & (off_l < LOUT)
    o_addr = b * OSD + c * OSR + off_l
    tl.store(Out + o_addr, xv, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, L = x.shape
        LO, LI = 2, 2
        LOUT = L + LO + LI
        out = torch.zeros((B, C, LOUT), dtype=x.dtype, device=x.device)
        XSD = C * L
        XSR = L
        OSD = C * LOUT
        OSR = LOUT
        BLOCK_L = 64
        grid = (B * C, triton.cdiv(LOUT, BLOCK_L))
        _relu_pad1d_kernel[grid](x, out, L, LOUT,
                                 XSD, XSR, OSD, OSR,
                                 LO, C, BLOCK_L=BLOCK_L)
        return out
