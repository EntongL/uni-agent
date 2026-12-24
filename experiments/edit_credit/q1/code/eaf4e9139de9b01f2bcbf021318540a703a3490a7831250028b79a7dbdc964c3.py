import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_loss_mean_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, numel, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        ax = tl.abs(x)
        loss = tl.where(ax < 1.0, 0.5 * x * x, ax - 0.5)
        total += loss
    tl.store(out_ptr, tl.sum(total, axis=0) / numel)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        out = torch.empty(1, device=x.device, dtype=x.dtype)
        BLOCK = 256
        _smooth_l1_loss_mean_kernel[(1,)](x, out, numel, BLOCK=BLOCK)
        return out
