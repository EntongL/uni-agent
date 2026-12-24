import torch
import triton
import triton.language as tl


@triton.jit
def _std_kernel(X, OUT, R, S, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * S
    offs = tl.arange(0, BLOCK_SIZE)
    rmask = offs < R
    x = tl.load(base + offs, mask=rmask, other=0.0)
    x = x.to(tl.float32)
    s = tl.sum(x, dtype=tl.float32)
    mean = s / tl.full((), R, dtype=tl.float32)
    xc = tl.where(rmask, x - mean, 0.0)
    ss = tl.sum(xc * xc, dtype=tl.float32)
    var = ss / tl.full((), R - 1, dtype=tl.float32)
    std = tl.sqrt(var)
    tl.store(OUT + row, std)


@triton.jit
def _combine_kernel(X, STD, OUT, HW, S, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < S
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    std = tl.load(STD + (offs // HW), mask=mask, other=0.0).to(tl.float32)
    out = std + std * x
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        R = x.shape[1]
        S = B * C * H * W
        HW = H * W
        out = torch.empty_like(x)
        std = torch.empty((S,), device=x.device, dtype=torch.float32)
        _std_kernel[(S,)](x, std, R, S, BLOCK_SIZE=triton.next_power_of_2(R))
        _combine_kernel[(triton.cdiv(S, 1024),)](x, std, out, HW, S, BLOCK_SIZE=1024)
        return out
