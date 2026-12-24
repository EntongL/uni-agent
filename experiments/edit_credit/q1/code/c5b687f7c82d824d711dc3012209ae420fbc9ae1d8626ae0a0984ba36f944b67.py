import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(
    X, OUT,
    H, W, pH, pW,
    pL, pT,
    min_val, max_val,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    row = tl.program_id(2)
    fill = tl.full((1,), 0.0, X.dtype).to(X.dtype)

    # Precomputed interior index math (Triton tl.where / tl.minimum, no torch ops):
    # interior rows map to [pT, pT+H) and interior cols to [pL, pL+W).
    xr = tl.minimum(row, H - 1)
    xr = tl.maximum(xr, 0)
    xc = tl.arange(0, W)
    inrow = (row >= pT) & (row < pT + H)
    inbase = (b * tl.num_programs(1) + c) * H * W + xr * W

    # Interior fill (contiguous width W, always in-bounds):
    cols = tl.arange(0, W)
    oki = inrow & (cols >= pL) & (cols < pL + W)
    xv = tl.load(X + inbase + xc, mask=oki, other=0.0)
    xv = tl.maximum(tl.minimum(xv, max_val), min_val)
    tl.store(OUT + (b * tl.num_programs(1) + c) * pH * pW + row * pW + cols,
             tl.where(oki, xv, fill), mask=cols < W)

    # Left border (cols [0, pL)):
    cols = tl.arange(0, BLOCK)
    ok = cols < pL
    tl.store(OUT + (b * tl.num_programs(1) + c) * pH * pW + row * pW + cols,
             tl.where(ok, fill, fill), mask=ok)

    # Right border (cols [pL+W, pW)):
    cols = pL + W + tl.arange(0, BLOCK)
    ok = cols < pW
    tl.store(OUT + (b * tl.num_programs(1) + c) * pH * pW + row * pW + cols,
             tl.where(ok, fill, fill), mask=ok)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.pad_size = tuple(pad_size)
        self.padding_value = float(padding_value)

    def forward(self, x):
        nB, nC, H, W = x.shape
        pL, pT, pR, pB = self.pad_size
        pH = H + pT + pB
        pW = W + pL + pR

        out = torch.empty((nB, nC, pH, pW), device=x.device, dtype=x.dtype)

        BLOCK = 64
        grid = (nB, nC, pH)
        _clamp_pad2d_kernel[grid](
            x, out,
            H, W, pH, pW,
            pL, pT,
            self.min_val, self.max_val,
            BLOCK=BLOCK,
        )
        return out
