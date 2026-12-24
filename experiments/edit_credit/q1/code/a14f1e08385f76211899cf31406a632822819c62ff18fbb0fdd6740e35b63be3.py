import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_interpolate_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    clip_value, scale_factor,
    BLOCK: tl.constexpr,
):
    # Each program handles a contiguous tile of output pixels (flattened).
    # Grid covers all tiles; no strided program loop.
    start = tl.program_id(0) * BLOCK
    total = N * C * OH * OW
    offs = start + tl.arange(0, BLOCK)
    mask = offs < total

    # Decompose flattened output index: ((n*C + c)*OH + oh)*OW + ow
    ow = offs % OW
    tmp = offs // OW
    oh = tmp % OH
    nc = tmp // OH
    c = nc % C
    n = nc // C

    # Nearest-neighbor downsample: map output coord back to input coord.
    ih = (oh * H) // OH
    iw = (ow * W) // OW

    in_idx = ((n * C + c) * H + ih) * W + iw
    x_vals = tl.load(x_ptr + in_idx, mask=mask, other=0.0)
    x_vals = tl.minimum(tl.maximum(x_vals, -clip_value), clip_value)
    tl.store(out_ptr + offs, x_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, scale_factor):
        super().__init__()
        self.clip_value = clip_value
        self.scale_factor = scale_factor

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        scale = self.scale_factor
        OH = max(1, int(H * scale))
        OW = max(1, int(W * scale))
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        total = N * C * OH * OW
        BLOCK = 1024
        grid = ((total + BLOCK - 1) // BLOCK,)
        _clip_interpolate_kernel[grid](
            x, out, N, C, H, W, OH, OW,
            self.clip_value, self.scale_factor,
            BLOCK=BLOCK,
        )
        return out
