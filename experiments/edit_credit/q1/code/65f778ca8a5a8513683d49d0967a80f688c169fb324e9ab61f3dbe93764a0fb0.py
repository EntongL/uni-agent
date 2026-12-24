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
    s = tl.sum(ae)
    tl.store(PART + pid, s)


@triton.jit
def _neg_l1_finalize_kernel(PART, OUT, numel, P, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < P
    pv = tl.load(PART + offs, mask=mask)
    # float32 grand sum of bounded per-program partials (no float64 cast,
    # which the Ascend/HiIR vcast path does not support).
    total = tl.sum(pv)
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
