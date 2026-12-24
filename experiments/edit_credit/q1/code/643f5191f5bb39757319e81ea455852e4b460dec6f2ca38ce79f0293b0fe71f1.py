import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_amax_kernel(x_ptr, out_ptr,
                     B, HW, C,
                     BLOCK_HW: tl.constexpr,
                     BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = B * HW

    hwv = tl.arange(0, BLOCK_HW)
    hw_mask = hwv < HW

    for idx in tl.range(pid, total, nprog):
        b = idx // HW
        hw = idx % HW
        half = C // 2
        base = x_ptr + b * C * HW + hw

        acc = tl.full((BLOCK_HW,), float("-inf"), dtype=tl.float32)
        for c0 in tl.range(0, half, BLOCK_C):
            c = c0 + tl.arange(0, BLOCK_C)
            c_mask = c < half
            x1 = tl.load(base + c[:, None] * HW + hwv[None, :],
                         mask=c_mask[:, None] & hw_mask[None, :], other=0.0)
            x2 = tl.load(base + (c[:, None] + half) * HW + hwv[None, :],
                         mask=c_mask[:, None] & hw_mask[None, :], other=0.0)
            val = x1 * tl.sigmoid(x2)
            acc = tl.maximum(acc, tl.max(val, axis=0))

        out = out_ptr + b * HW + hw
        tl.store(out + hwv, acc, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, H, W), device=x.device, dtype=x.dtype)
        BLOCK_HW = 256
        BLOCK_C = 16
        grid = (256,)
        _glu_amax_kernel[grid](x, out, B, HW, C,
                               BLOCK_HW=BLOCK_HW, BLOCK_C=BLOCK_C)
        return out
