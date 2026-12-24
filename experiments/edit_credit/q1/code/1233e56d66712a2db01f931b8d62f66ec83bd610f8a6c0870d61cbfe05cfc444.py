import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    # Compute population std over the whole tensor, then torch.all of that scalar.
    # torch.std default is unbiased (ddof=1). Result is a scalar bool tensor.
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, n_elements, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        vals = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
    n = tl.cast(n_elements, tl.float32)
    mean = total / n
    # unbiased variance: sum((x-mean)^2)/(n-1) = (sum_sq - n*mean^2)/(n-1)
    var = (total_sq - n * mean * mean) / (n - 1.0)
    std = tl.sqrt(tl.maximum(var, 0.0))
    # torch.all on a 0-dim tensor returns True if the value is nonzero.
    result = tl.cast(std != 0.0, tl.int8)
    tl.store(out_ptr, result)


def _std_all(x):
    x = x.contiguous()
    out = torch.empty((), dtype=torch.bool, device=x.device)
    n_elements = x.numel()
    _std_all_kernel[(1,)](x, out, n_elements, BLOCK=1024)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _std_all(x)
