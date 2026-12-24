import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_partial_kernel(X, T, PART, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    xv = tl.load(X + offs, mask=mask)
    tv = tl.load(T + offs, mask=mask)
    # loss element = |neg(x) - t| = |-x - t| = |x + t|
    diff = tl.where(mask, xv + tv, 0.0)
    ae = tl.abs(diff)
    ae64 = ae.to(tl.float64)
    acc = tl.zeros((1,), dtype=tl.float64)
    c = tl.zeros((1,), dtype=tl.float64)
    for i in tl.static_range(BLOCK_SIZE):
        v = ae64[i].to(tl.float64)
        y = v - c
        t = acc + y
        c = (t - acc) - y
        acc = t
    tl.store(PART + pid, tl.sum(acc).to(tl.float32))


@triton.jit
def _neg_l1_finalize_kernel(PART, OUT, numel, P, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < P
    pv = tl.load(PART + offs, mask=mask)
    dv = pv.to(tl.float64)
    acc = tl.zeros((1,), dtype=tl.float64)
    c = tl.zeros((1,), dtype=tl.float64)
    for i in tl.static_range(BLOCK_SIZE):
        v = tl.where(mask[i], dv[i], 0.0).to(tl.float64)
        y = v - c
        t = acc + y
        c = (t - acc) - y
        acc = t
    total = tl.sum(acc)
    mean = total / tl.full((), numel, tl.float64)
    tl.store(OUT, mean.to(tl.float32))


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
        _neg_l1_partial_kernel[(P,)](x, target, part, numel, BLOCK_SIZE=BLOCK)
        _neg_l1_finalize_kernel[(1,)](part, out, numel, P, BLOCK_SIZE=triton.next_power_of_2(P))
        return out


def get_inputs():
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    return [x, target]


def get_init_inputs():
    return [128, 128]
