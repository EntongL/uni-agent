import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _l1_partial_kernel(X, T, partial, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    xv = tl.load(X + offs, mask=mask)
    tv = tl.load(T + offs, mask=mask)
    # loss element = |neg(x) - t| = |-x - t| = |x + t|
    absdiff = tl.abs(xv + tv)
    s = tl.sum(tl.where(mask, absdiff, 0.0))
    tl.store(partial + pid, s)


@triton.jit
def _l1_finalize_kernel(partial, numel, mean_ptr, P, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < P
    vals = tl.load(partial + offs, mask=mask)
    total = tl.sum(vals)
    result = total / numel
    tl.store(mean_ptr, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        numel = x.numel()
        BLOCK_SIZE = 1024
        P = triton.cdiv(numel, BLOCK_SIZE)
        dev = x.device
        partial = torch.empty(P, device=dev, dtype=torch.float32)
        _l1_partial_kernel[(P,)](x, target, partial, numel, BLOCK_SIZE=BLOCK_SIZE)
        out = torch.empty((), device=dev, dtype=torch.float32)
        _l1_finalize_kernel[(1,)](partial, numel, out, P, BLOCK_SIZE=1024)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    return [x, target]


def get_init_inputs():
    return [128, 128]
