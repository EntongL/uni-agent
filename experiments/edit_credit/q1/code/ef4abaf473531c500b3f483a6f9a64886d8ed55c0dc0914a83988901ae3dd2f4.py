import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_kernel(
    x_ptr, out_ptr,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(0, total, num_progs * BLOCK):
        idx = off + pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        v = tl.load(x_ptr + idx, mask=mask, other=0.0)
        tl.store(out_ptr + idx, tl.math.erf(v), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        up = torch.nn.functional.interpolate(
            x, scale_factor=self.scale_factor, mode=self.mode,
            align_corners=False,
        )
        out = torch.zeros_like(up)
        total = up.numel()
        BLOCK = 512
        grid = (256,)
        _erf_kernel[grid](
            up, out, total,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
