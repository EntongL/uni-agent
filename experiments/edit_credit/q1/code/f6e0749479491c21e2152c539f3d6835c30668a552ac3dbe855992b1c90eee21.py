import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_kernel(X, OUT, n_elem, BLOCK_SIZE: tl.constexpr):
    # X is a flattened contiguous view of the input tensor
    # OUT is a float32 scalar buffer
    acc_sum = tl.zeros((), dtype=tl.float32)
    acc_sq = tl.zeros((), dtype=tl.float32)
    count = 0
    for start in range(0, n_elem, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        acc_sum += tl.sum(x)
        acc_sq += tl.sum(x * x)
        count += tl.sum(mask.to(tl.float32))
    n = count
    mean = acc_sum / n
    var = acc_sq / n - mean * mean
    # clamp tiny negative from fp rounding
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var)
    tl.store(OUT, std)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_flat = x.contiguous()
        n_elem = x.numel()
        out = torch.empty((), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 1024
        _std_kernel[(1,)](x_flat, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        # torch.std(x) -> scalar tensor; torch.all(scalar) -> bool scalar tensor
        result = torch.all(out)
        return result
