import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# CPU golden reference, mirrors reference.py: mish(x)/2 -> hardsigmoid
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.mish = nn.Mish()

    def forward(self, x):
        x = self.mish(x)
        x = x / 2.0
        x = F.hardsigmoid(x)
        return x


@triton.jit
def _mish_half_hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    start = tl.program_id(0) * BLOCK_SIZE
    for base in tl.range(start, N, BLOCK_SIZE * tl.num_programs(0)):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        neg_exp = tl.exp(-x)
        sig = 1.0 / (1.0 + neg_exp)
        h = x * sig * 0.5
        y = h * 0.2 + 0.5
        y = tl.minimum(tl.maximum(y, 0.0), 1.0)
        tl.store(Y + offs, y, mask=mask)


def _candidate_mish_hardsigmoid(x):
    # x is a contiguous CPU float32 tensor; returns float32 CPU tensor of same shape
    x = x.contiguous()
    out = torch.empty_like(x)
    N = x.numel()
    _mish_half_hardsigmoid_kernel[(256,)](x, out, N, BLOCK_SIZE=1024)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _candidate_mish_hardsigmoid(x)


def get_inputs():
    return [torch.randn(64, 128, 128, dtype=torch.float32)]


def get_init_inputs():
    return []
