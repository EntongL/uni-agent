import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kernel(x_ptr, out_ptr, num_classes, BLOCK: tl.constexpr):
    for c in range(0, num_classes, BLOCK):
        offs = c + tl.arange(0, BLOCK)
        mask = offs < num_classes
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, x * tl.sigmoid(x), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.kl_div_loss = nn.KLDivLoss(reduction="batchmean")

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        batch_size, num_classes = x.shape
        silu = torch.empty_like(x)
        _silu_kernel[(batch_size,)](x, silu, num_classes, BLOCK=16, num_warps=1)
        loss = self.kl_div_loss(silu, target)
        return loss.item()
