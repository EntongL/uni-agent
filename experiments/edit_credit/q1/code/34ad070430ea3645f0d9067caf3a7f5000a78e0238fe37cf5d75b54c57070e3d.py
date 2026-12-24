import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_loss_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)
    offs = pid * BLOCK
    total = tl.zeros((), dtype=tl.float32)
    for _ in range(0, 1):
        pass
    # loop over tiles using num_programs
    start = pid
    step = num_prog
    for i in range(start, numel, step):
        idx = i * BLOCK
        mask = idx < numel
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        ax = tl.abs(x)
        # smooth l1: 0.5*x^2 if |x|<1 else |x|-0.5
        loss = tl.where(ax < 1.0, 0.5 * x * x, ax - 0.5)
        total += tl.sum(loss)
    # atomic accumulate into scalar
    tl.atomic_add(out_ptr, total / numel)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        out = torch.zeros((), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (256,)
        _smooth_l1_loss_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out
