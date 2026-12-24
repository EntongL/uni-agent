import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _neg_l1_loss_kernel(X, T, out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    t = tl.load(T + offs, mask=mask)
    # l1 loss between -x and t with mean reduction: mean(|-x - t|)
    diff = tl.abs(-x - t)
    s = tl.sum(diff, 0)
    tl.atomic_add(out, s)


def _neg_l1_loss(x, target):
    x = x.contiguous()
    target = target.contiguous()
    N = x.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    out = torch.zeros((), device=x.device, dtype=x.dtype)
    _neg_l1_loss_kernel[grid](x, target, out, N, BLOCK_SIZE=BLOCK_SIZE)
    # divide by N for mean reduction
    out = out / N
    return out


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        return _neg_l1_loss(x, target)
