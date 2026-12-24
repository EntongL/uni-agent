import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(X, Y, L, Lp,
                       PL: tl.constexpr, PR: tl.constexpr,
                       BLOCK_L: tl.constexpr):
    row = tl.program_id(0)
    t = tl.program_id(1)
    xb = X + row * L
    yb = Y + row * Lp

    # interior region tile t: out [PL + t*BL, PL + t*BL + BL) <- relu(x[l]) where l = out - PL
    o0 = t * BLOCK_L
    out = o0 + PL + tl.arange(0, BLOCK_L)
    m = (out >= PL) & (out < (PL + L))
    x = tl.load(xb + (out - PL), mask=m)
    tl.store(yb + out, tl.maximum(x, 0.0), mask=m)

    # pad regions written only by tile 0 to avoid redundant stores
    if t == 0:
        lo = tl.arange(0, BLOCK_L)
        tl.store(yb + lo, tl.zeros((BLOCK_L,), dtype=Y.dtype.element_ty), mask=lo < PL)
        ro = (PL + L) + tl.arange(0, BLOCK_L)
        tl.store(yb + ro, tl.zeros((BLOCK_L,), dtype=Y.dtype.element_ty), mask=ro < Lp)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, L = x.shape
        PL, PR = 2, 2
        Lp = L + PL + PR
        y = torch.empty((B, C, Lp), device=x.device, dtype=x.dtype)
        n_rows = B * C

        BLOCK_L = 128
        n_in = (L + BLOCK_L - 1) // BLOCK_L
        _relu_pad1d_kernel[(n_rows, n_in)](x, y, L, Lp,
                                           PL=PL, PR=PR, BLOCK_L=BLOCK_L)
        return y
