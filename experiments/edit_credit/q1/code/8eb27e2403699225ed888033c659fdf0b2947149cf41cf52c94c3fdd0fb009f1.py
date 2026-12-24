import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for base in range(pid * BLOCK, N, num * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        # gelu tanh approximation (matches torch.nn.functional.gelu default)
        x = x * 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))
        tl.store(Out + offs, x, mask=mask)


@triton.jit
def _xent_loss_kernel(X, Target, Loss, C, HW, B, BLOCK: tl.constexpr):
    # X layout: [C, B, HW]. Target layout: [B, HW].
    # One program per (c, b, hw) position; accumulate per-position loss.
    pos = tl.program_id(0)
    hw = pos % HW
    b = (pos // HW) % B
    offs = tl.arange(0, BLOCK)
    mask = offs < C
    t = tl.load(Target + b * HW + hw)
    ptr = X + offs * (B * HW) + b * HW + hw
    x = tl.load(ptr, mask=mask, other=float('-inf'))
    xmax = tl.max(tl.where(mask, x, float('-inf')), axis=0)
    e = tl.exp(tl.where(mask, x - xmax, float('-inf')))
    lse = xmax + tl.log(tl.sum(e, axis=0))
    xt = tl.sum(tl.where(offs == t, x, 0.0), axis=0)
    tl.atomic_add(Loss, lse - xt)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, target):
        device = x.device
        C, B, H, W = x.shape
        HW = H * W
        n = C * B * HW
        act = torch.empty_like(x)
        BLOCK = 1024
        _gelu_kernel[(256,)](x, act, n, BLOCK=BLOCK)
        loss = torch.zeros((), device=device, dtype=act.dtype)
        total = C * B * HW
        _xent_loss_kernel[(total,)](act, target, loss, C, HW, B, BLOCK=32)
        return loss / total


if __name__ == "__main__":
    import torch.nn.functional as F
    m = ModelNew(10)
    x = torch.randn(16, 10, 256, 256)
    target = torch.randint(10, (16, 256, 256))
    print(m(x, target))
    print(nn.CrossEntropyLoss()(F.gelu(x), target))
