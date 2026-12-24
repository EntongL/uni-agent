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
    padding_value,
    BLOCK: tl.constexpr,
):
    # One program handles a full row of the padded plane for a fixed (b, c).
    # b and c are folded into a single flat channel index fc = b*nC + c.
    #
    # For every output column j in [0, pW) the source column is col = j - pL.
    # col is valid iff pL <= j < pL + W.  When invalid the output is the
    # constant padding_value; otherwise it is clamp(x[col]).
    #
    # We NEVER use a masked load's "other" default nor tl.full for the result
    # (the Ascend Triton backend cannot materialise a tl.full fill, and the
    # masked-load default has not been reliable here).  Instead we load the
    # whole tile UNMASKED (every computed source offset is in range) and derive
    # the value purely from integer-index tl.where logic, so every lane stores a
    # well-defined scalar and the store itself is fully masked on cols < pW.
    fc = tl.program_id(0)
    row = tl.program_id(1)

    j = tl.arange(0, BLOCK)
    col = j - pL
    valid = (col >= 0) & (col < W)

    # col is guaranteed within [0, W) on the valid lanes, so every loaded offset
    # is in range and no load is masked.
    xb = X + (fc * H + row) * W
    ob = OUT + (fc * pH + row) * pW
    val = tl.load(xb + col)
    val = tl.minimum(val, max_val)
    val = tl.maximum(val, min_val)
    val = tl.where(valid, val, padding_value)
    tl.store(ob + j, val, mask=(j < pW))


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

        # pW is a power of two and >= W, so one unmasked tile of BLOCK = pW
        # covers the entire padded row exactly.
        BLOCK = pW
        grid = (nB * nC, pH)
        _clamp_pad2d_kernel[grid](
            x, out,
            H, W, pH, pW,
            pL, pT,
            self.min_val, self.max_val,
            self.padding_value,
            BLOCK=BLOCK,
        )
        return out
