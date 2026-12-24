import torch
import triton
import triton.language as tl


@triton.jit
def _std_kernel(X, STD, R, S, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * S
    offs = tl.arange(0, BLOCK)
    m = offs < R
    x = tl.load(base + offs, mask=m, other=0.0).to(tl.float32)
    mean = tl.sum(x) / R.to(tl.float32)
    d = tl.where(m, x - mean, 0.0)
    var = tl.sum(d * d) / (R - 1).to(tl.float32)
    tl.store(STD + row, tl.sqrt(var))


@triton.jit
def _combine_kernel(X, STD, OUT, HW, S, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < S
    x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
    s = tl.load(STD + (offs // HW), mask=m, other=0.0).to(tl.float32)
    tl.store(OUT + offs, s + s * x, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        R = C
        HW = H * W
        S = B * C * HW
        out = torch.empty_like(x)
        std = torch.empty((S,), device=x.device, dtype=torch.float32)
        _std_kernel[(S,)](x, std, R, S, BLOCK=triton.next_power_of_2(R))
        _combine_kernel[(triton.cdiv(S, 1024),)](x, std, out, HW, S, BLOCK=1024)
        return out
