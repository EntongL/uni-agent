import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_mean_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    # out_ptr points to a 2-element buffer: [0] = sum, [1] = count (numel)
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, numel, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        x = tl.load(x_ptr + idx, mask=mask)
        ax = tl.abs(x)
        loss = tl.where(ax < 1.0, 0.5 * x * x, ax - 0.5)
        tl.atomic_add(out_ptr + 0, tl.sum(loss, axis=0))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        acc = torch.zeros(1, device=x.device, dtype=torch.float32)
        BLOCK = 256
        grid = (256,)
        _smooth_l1_mean_kernel[grid](x, acc, numel, BLOCK=BLOCK)
        # divide by numel entirely in Triton
        _div_kernel[(1,)](acc, numel, BLOCK=1)
        return acc


@triton.jit
def _div_kernel(ptr, numel, BLOCK: tl.constexpr):
    tl.store(ptr, tl.load(ptr) / numel)
