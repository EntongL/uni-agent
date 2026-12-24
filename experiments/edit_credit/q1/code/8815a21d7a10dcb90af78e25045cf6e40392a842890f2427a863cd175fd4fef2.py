import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_fused_kernel(X, T, OUT, numel, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    xv = tl.load(X + offs, mask=mask)
    tv = tl.load(T + offs, mask=mask)
    # loss element = |neg(x) - t| = |-x - t| = |x + t|
    diff = tl.where(mask, xv + tv, 0.0)
    ae = tl.abs(diff)
    total = tl.sum(ae)
    mean = total / numel
    tl.store(OUT, mean)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        numel = x.numel()
        BLOCK = triton.next_power_of_2(numel)
        out = torch.empty((), device=x.device, dtype=torch.float32)
        _neg_l1_fused_kernel[(1,)](x, target, out, numel, BLOCK_SIZE=BLOCK)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    return [x, target]


def get_init_inputs():
    return [128, 128]
