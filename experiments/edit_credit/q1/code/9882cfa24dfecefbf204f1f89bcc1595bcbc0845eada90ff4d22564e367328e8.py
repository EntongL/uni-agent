import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_kernel(x_ptr, target_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    target = tl.load(target_ptr + offs, mask=mask)
    sig = tl.sigmoid(x)
    loss = target * (tl.log(target) - sig)
    tl.store(out_ptr + offs, loss, mask=mask)


@triton.jit
def _mean_kernel(out_ptr, out2_ptr, numel, BLOCK: tl.constexpr):
    total = tl.zeros((1,), dtype=tl.float32)
    for start in range(0, numel, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel
        v = tl.load(out_ptr + offs, mask=mask)
        total += tl.sum(v)
    tl.store(out2_ptr, total / numel)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        numel = x.numel()
        out = torch.empty_like(x)
        result = torch.empty((), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _kl_div_loss_kernel[grid](x, target, out, numel, BLOCK=BLOCK)
        _mean_kernel[(1,)](out, result, numel, BLOCK=BLOCK)
        return result
