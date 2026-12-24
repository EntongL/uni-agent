import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_mean_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, numel, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        x = tl.load(x_ptr + idx, mask=mask)
        ax = tl.abs(x)
        loss = tl.where(ax < 1.0, 0.5 * x * x, ax - 0.5)
        tl.store(out_ptr + idx, loss, mask=mask)
        tl.atomic_add(out_ptr + numel, tl.sum(loss, axis=0))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        out_sum = torch.zeros(1, device=x.device, dtype=torch.float32)
        BLOCK = 256
        grid = (256,)
        _smooth_l1_mean_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out_sum / numel
