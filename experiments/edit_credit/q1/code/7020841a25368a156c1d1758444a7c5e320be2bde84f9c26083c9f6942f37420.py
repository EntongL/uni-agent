import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_reduce_kernel(X, T, PART, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    xv = tl.load(X + offs, mask=mask)
    tv = tl.load(T + offs, mask=mask)
    # loss element = |neg(x) - t| = |-x - t| = |x + t|
    diff = tl.where(mask, xv + tv, 0.0)
    ae = tl.abs(diff)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for j in tl.static_range(BLOCK_SIZE):
        acc = tl.where(j == 0, ae[j].to(tl.float32), acc) + ae[j].to(tl.float32)
    s = tl.sum(acc)
    tl.store(PART + pid, s)


@triton.jit
def _neg_l1_finalize_kernel(PART, OUT, numel, P, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < P
    vals = tl.load(PART + offs, mask=mask)
    total = tl.sum(tl.where(mask, vals, 0.0))
    mean = total / tl.full((), numel, tl.float32)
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
        BLOCK = 256
        P = triton.cdiv(numel, BLOCK)
        dev = x.device
        part = torch.empty(P, device=dev, dtype=torch.float32)
        out = torch.empty((), device=dev, dtype=torch.float32)
        _neg_l1_reduce_kernel[(P,)](x, target, part, numel, BLOCK_SIZE=BLOCK)
        _neg_l1_finalize_kernel[(1,)](part, out, numel, P, BLOCK_SIZE=triton.next_power_of_2(P))
        return out


def get_inputs():
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    return [x, target]


def get_init_inputs():
    return [128, 128]
