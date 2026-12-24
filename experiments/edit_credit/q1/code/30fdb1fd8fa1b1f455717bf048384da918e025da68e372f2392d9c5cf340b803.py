import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(X, Out,
                       N, L, LO,
                       BLOCK_L: tl.constexpr):
    row = tl.program_id(0)
    col_start = tl.program_id(1) * BLOCK_L
    off_l = col_start + tl.arange(0, BLOCK_L)
    x_mask = (off_l >= LO) & (off_l < LO + L)
    xv = tl.load(X + row * (LO + L) + off_l, mask=x_mask, other=0.0)
    xv = tl.maximum(xv, 0.0)
    out_mask = off_l < (LO + L + 2)
    out_mask &= (off_l >= LO) & (off_l < LO + L + 2)
    tl.store(Out + row * (LO + L + 2) + off_l, xv, mask=out_mask)


@triton.jit
def _relu_pad1d_kernel_full(X, Out,
                            L, LO,
                            BLOCK_L: tl.constexpr):
    row = tl.program_id(0)
    col_start = tl.program_id(1) * BLOCK_L
    off_l = col_start + tl.arange(0, BLOCK_L)
    x_mask = (off_l >= LO) & (off_l < LO + L)
    xv = tl.load(X + row * (LO + L) + off_l, mask=x_mask, other=0.0)
    xv = tl.maximum(xv, 0.0)
    out_mask = (off_l >= LO) & (off_l < LO + L + 2)
    tl.store(Out + row * (LO + L + 2) + off_l, xv, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, L = x.shape
        LO, LI = 2, 2
        out_L = LO + L + LI
        out = torch.zeros((B, C, out_L), dtype=x.dtype, device=x.device)
        # fill zero borders explicitly via masked load giving 0 for pad region handled by zeros init
        # rows: B*C
        BLOCK_L = 64
        grid = (B * C, triton.cdiv(out_L, BLOCK_L))
        _relu_pad1d_kernel_full[(grid)](x, out, L, LO, BLOCK_L=BLOCK_L)
        return out
