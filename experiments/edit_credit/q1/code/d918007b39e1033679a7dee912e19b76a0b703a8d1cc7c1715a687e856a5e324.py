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
    pid = tl.program_id(0)
    # Each program handles one output pixel (oh, ow) for all channels of one batch.
    # Total output pixels = N * OH * OW
    total = N * OH * OW
    if pid >= total:
        return
    ow = pid % OW
    oh = (pid // OW) % OH
    n = pid // (OH * OW)

    # Nearest-neighbor downsample: map output coord back to input coord.
    ih = (oh * H) // OH
    iw = (ow * W) // OW

    for c in range(C):
        base = ((n * C + c) * H + ih) * W + iw
        val = tl.load(x_ptr + base)
        val = tl.minimum(tl.maximum(val, -clip_value), clip_value)
        out_idx = ((n * C + c) * OH + oh) * OW + ow
        tl.store(out_ptr + out_idx, val)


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
        total = N * OH * OW
        grid = (total,)
        _clip_interpolate_kernel[grid](
            x, out, N, C, H, W, OH, OW,
            self.clip_value, self.scale_factor,
            BLOCK=1,
        )
        return out
