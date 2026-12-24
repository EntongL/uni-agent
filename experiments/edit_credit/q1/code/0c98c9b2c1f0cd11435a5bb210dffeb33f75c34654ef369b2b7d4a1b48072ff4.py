import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_reduce_kernel(X, Target, Partial, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    t = tl.load(Target + offs, mask=mask)
    val = tl.abs(x + t)  # |x + t| == |-(neg(x) - target)|
    acc = tl.sum(val, axis=0)
    tl.store(Partial + pid, acc)


@triton.jit
def _finalize_kernel(Partial, NumPartials, N, OUT, BLOCK_SIZE: tl.constexpr):
    acc = tl.zeros((), dtype=Partial.dtype.element_ty)
    for i in range(0, NumPartials, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < NumPartials
        part = tl.load(Partial + offs, mask=mask, other=0.0)
        acc += tl.sum(part, axis=0)
    mean = acc / N
    tl.store(OUT, mean)


def _mean_abs_sum_neg(x, target):
    # L1 loss (mean) between neg(x) and target == mean(|x + target|)
    xf = x.reshape(-1)
    tf = target.reshape(-1)
    N = xf.numel()
    if N == 0:
        return torch.zeros((), device=x.device, dtype=x.dtype)

    BLOCK_SIZE = 1024
    NUM_PARTIALS = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
    partial = torch.empty(NUM_PARTIALS, device=x.device, dtype=x.dtype)
    _neg_l1_reduce_kernel[(NUM_PARTIALS,)](xf, tf, partial, N, BLOCK_SIZE=BLOCK_SIZE)

    out = torch.empty((), device=x.device, dtype=x.dtype)
    _finalize_kernel[(1,)](partial, NUM_PARTIALS, N, out, BLOCK_SIZE=1024)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        return _mean_abs_sum_neg(x, target)
