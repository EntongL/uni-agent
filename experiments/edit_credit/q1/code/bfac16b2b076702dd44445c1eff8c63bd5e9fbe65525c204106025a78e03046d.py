import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(
    X, OUT,
    H, W, pH, pW,
    pL, pT,
    min_val, max_val, fill_val,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    row = tl.program_id(2)

    xb = X + ((b * tl.num_programs(1) + c) * H + (row - pT)) * W
    ob = OUT + ((b * tl.num_programs(1) + c) * pH + row) * pW

    for s in range(0, pW, BLOCK):
        cols = s + tl.arange(0, BLOCK)
        cmask = cols < pW
        col = cols - pL
        ok = cmask & (row >= pT) & (col >= 0) & (col < W)
        val = tl.load(xb + col, mask=ok, other=fill_val)
        val = tl.maximum(tl.minimum(val, max_val), min_val)
        val = tl.where(ok, val, fill_val)
        tl.store(ob + cols, val, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = tuple(pad_size)
        self.padding_value = padding_value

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
            self.min_val, self.max_val, self.padding_value,
            BLOCK=BLOCK,
        )
        return out
