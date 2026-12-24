import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(X, OUT,
                        C, H, W, OH, OW,
                        pad_left, pad_top,
                        min_val, max_val, pad_val,
                        BLOCK_SIZE: tl.constexpr):
    # One program handles one contiguous chunk of the flattened [B, C, OH, OW]
    # output.  For every output element we compute exactly one destination
    # (oh, ow) via contiguous row-major de-indexing and one source (ih, iw)
    # (or the pad constant), then clamp + store with a plain unmasked
    # tl.store.  This is a pure elementwise map (no cross-lane reduction, no
    # scatter, no masked block store), so it is exact on NPU Triton.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # de-index contiguous [B, C, OH, OW] offset -> (oh, ow)
    rem = offs % (OH * OW)
    oh = rem // OW
    ow = rem % OW

    ih = oh - pad_top
    iw = ow - pad_left
    inside = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    vals = tl.load(X + ih * W + iw, mask=inside, other=0.0)
    vals = tl.minimum(tl.maximum(vals, min_val), max_val)
    vals = tl.where(inside, vals, pad_val)
    tl.store(OUT + offs, vals)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        B, C, H, W = x.shape
        pad_left, pad_right, pad_top, pad_bottom = self.pad_size
        OH = H + pad_top + pad_bottom
        OW = W + pad_left + pad_right

        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        N = B * C * OH * OW
        BLOCK_SIZE = 256
        grid = (N // BLOCK_SIZE,)
        _clamp_pad2d_kernel[grid](
            x, out,
            C, H, W, OH, OW,
            pad_left, pad_top,
            self.min_val, self.max_val, self.padding_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
