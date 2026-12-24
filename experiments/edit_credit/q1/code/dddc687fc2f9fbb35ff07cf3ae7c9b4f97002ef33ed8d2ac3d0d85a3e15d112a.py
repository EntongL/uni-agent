import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_mean_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, numel, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        ax = tl.abs(x)
        # smooth_l1: 0.5*x^2 if |x|<1 else |x|-0.5
        loss = tl.where(ax < 1.0, 0.5 * x * x, ax - 0.5)
        tl.atomic_add(out_ptr, tl.sum(loss, axis=0), mask=None)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        out = torch.zeros(1, device=x.device, dtype=x.dtype)
        BLOCK = 256
        grid = (256,)
        _smooth_l1_mean_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out / numel
