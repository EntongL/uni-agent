import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_mean_kernel(x_ptr, t_ptr, out_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    t = tl.load(t_ptr + offs, mask=mask, other=0.0).to(tl.float64)

    # F.binary_cross_entropy_with_logits (reduction='none') elementwise:
    # max(x,0) - x*t + log(1 + exp(-abs(x)))
    pos = tl.maximum(x, 0.0)
    ax = tl.abs(x)
    lse = tl.log(1.0 + tl.exp(-ax))
    loss_elem = pos - x * t + lse

    s = tl.sum(loss_elem, axis=0)
    tl.atomic_add(out_ptr, s)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        total = logits.numel()
        out = torch.zeros(1, device=logits.device, dtype=torch.float64)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _bce_mean_kernel[grid](logits, targets, out, total, BLOCK_SIZE=BLOCK_SIZE)

        mean = out.to(torch.float32) / float(total)
        clipped = torch.clip(mean, 0.0, 1.0)
        return clipped


def get_inputs():
    logits = torch.randn(128, 10)
    targets = torch.empty(128, 10).random_(2)
    return [logits, targets]


def get_init_inputs():
    return []
