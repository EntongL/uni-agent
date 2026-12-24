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
    mean = tl.sum(x) / R
    xc = tl.where(rmask, x - mean, 0.0)
    var = tl.sum(xc * xc) / (R - 1)
    std = tl.sqrt(var)
    tl.store(OUT + row, std)


@triton.jit
def _combine_kernel(X, STD, OUT, H, W, S, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < S
    x = tl.load(X + offs, mask=mask, other=0.0)
    std = tl.load(STD + (offs // (H * W)), mask=mask, other=0.0)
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
        out = torch.empty_like(x)
        std = torch.empty((B * C * H * W,), device=x.device, dtype=x.dtype)
        _std_kernel[(B * C * H * W,)](x, std, R, S, BLOCK_SIZE=triton.next_power_of_2(R))
        _combine_kernel[(triton.cdiv(S, 1024),)](x, std, out, H, W, S, BLOCK_SIZE=1024)
        return out
