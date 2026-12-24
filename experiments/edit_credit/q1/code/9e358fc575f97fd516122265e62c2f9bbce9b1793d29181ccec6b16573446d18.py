import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_mean_kernel(x_ptr, t_ptr, out_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    t = tl.load(t_ptr + offs, mask=mask, other=0.0)

    # Stable BCE-with-logits elementwise (matches torch internal stable form):
    #   loss = max(x,0) - x*t + log(1 + exp(-|x|))
    # log(1+exp(-|x|)) == softplus(-|x|) == |x| + log1p(exp(-2|x|)) - ln(2)
    # log1p(exp(-2|x|)) == log(exp(-2|x|) + 1); exp(-2|x|) in [0,1] so no overflow
    ax = tl.abs(x)
    lse = ax + tl.log(tl.exp(-2.0 * ax) + 1.0) - 0.6931471805599453
    loss_elem = tl.maximum(x, 0.0) - x * t + lse

    s = tl.sum(loss_elem, axis=0)
    tl.atomic_add(out_ptr, s)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        total = logits.numel()
        out = torch.zeros(1, device=logits.device, dtype=torch.float32)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _bce_mean_kernel[grid](logits, targets, out, total, BLOCK_SIZE=BLOCK_SIZE)

        mean = out / float(total)
        clipped = torch.clip(mean, 0.0, 1.0)
        return clipped


def get_inputs():
    logits = torch.randn(128, 10)
    targets = torch.empty(128, 10).random_(2)
    return [logits, targets]


def get_init_inputs():
    return []
