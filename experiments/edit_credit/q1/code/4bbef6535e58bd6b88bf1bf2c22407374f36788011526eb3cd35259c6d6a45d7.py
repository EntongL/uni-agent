import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(X, OUT, n_elem, BLOCK_SIZE: tl.constexpr):
    # X is a flattened contiguous view of the input tensor
    # OUT is a uint8 scalar buffer holding the bool result of torch.all(torch.std(x))
    acc_sum = tl.zeros((), dtype=tl.float32)
    acc_sq = tl.zeros((), dtype=tl.float32)
    for start in range(0, n_elem, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        acc_sum += tl.sum(x)
        acc_sq += tl.sum(x * x)
    n = n_elem.to(tl.float32)
    mean = acc_sum / n
    var = acc_sq / n - mean * mean
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var)
    # torch.all on a 0-dim tensor: true iff the single value is non-zero
    all_val = (std != 0.0).to(tl.uint8)
    tl.store(OUT, all_val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_flat = x.contiguous()
        n_elem = x.numel()
        out = torch.empty((), device=x.device, dtype=torch.uint8)
        BLOCK_SIZE = 1024
        _std_all_kernel[(1,)](x_flat, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        result = out.to(torch.bool)
        return result
