import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_interpolate_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    clip_value, scale_factor,
    BLOCK_C: tl.constexpr,
):
    total = N * OH * OW
    pid0 = tl.program_id(0)
    num = tl.num_programs(0)
    for pid in range(pid0, total, num):
        ow = pid % OW
        oh = (pid // OW) % OH
        n = pid // (OH * OW)

        # Nearest-neighbor downsample: map output coord back to input coord.
        ih = (oh * H) // OH
        iw = (ow * W) // OW

        c_off = tl.arange(0, BLOCK_C)
        c_mask = c_off < C
        # input row base for this (n, ih, iw), across channels
        in_base = ((n * C) * H + ih) * W + iw
        x_vals = tl.load(x_ptr + in_base + c_off * (H * W), mask=c_mask, other=0.0)
        x_vals = tl.minimum(tl.maximum(x_vals, -clip_value), clip_value)
        out_base = ((n * C) * OH + oh) * OW + ow
        tl.store(out_ptr + out_base + c_off * (OH * OW), x_vals, mask=c_mask)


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
        grid = (256,)
        _clip_interpolate_kernel[grid](
            x, out, N, C, H, W, OH, OW,
            self.clip_value, self.scale_factor,
            BLOCK_C=4,
        )
        return out
