import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_kernel(x_ptr, target_ptr, acc_ptr, numel, BLOCK: tl.constexpr):
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, numel, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask)
        target = tl.load(target_ptr + offs, mask=mask)
        sig = tl.sigmoid(x)
        loss = target * (tl.log(target) - sig)
        total += loss
    tl.atomic_add(acc_ptr, tl.sum(total))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        numel = x.numel()
        acc = torch.zeros(1, device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (1,)
        _kl_div_loss_kernel[grid](x, target, acc, numel, BLOCK=BLOCK)
        result = acc / numel
        return result
