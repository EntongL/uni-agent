import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    # Compute population standard deviation of the whole (contiguous) tensor
    # and reduce it to a single boolean: std != 0  (matches torch.all(std_scalar)).
    base = X.to(tl.pointer_type(tl.float32))
    offs = tl.arange(0, BLOCK_SIZE)
    acc_sum = tl.zeros((), dtype=tl.float32)
    acc_sq = tl.zeros((), dtype=tl.float32)
    total = tl.cast(n_elements, tl.int64)
    for start in range(0, total, BLOCK_SIZE):
        idx = start + offs
        mask = idx < total
        v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        acc_sum += tl.sum(v)
        acc_sq += tl.sum(v * v)
    n = tl.cast(total, tl.float32)
    mean = acc_sum / n
    var = acc_sq / n - mean * mean
    # guard against tiny negative variance from floating point round-off
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var)
    is_nonzero = std != 0.0
    tl.store(OUT, is_nonzero)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        _std_all_kernel[(1,)](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
