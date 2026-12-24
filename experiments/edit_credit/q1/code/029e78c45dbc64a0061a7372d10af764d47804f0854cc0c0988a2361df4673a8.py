import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linspace_tan_kernel(n, out_ptr):
    pid = tl.program_id(0)
    idx = tl.arange(0, 64)
    if n == 1:
        vals = tl.zeros([64], dtype=tl.float32)
    else:
        vals = idx.to(tl.float32) * (1.0 / (n - 1))
    vals = tl.where(idx < n, vals, 0.0)
    result = tl.math.tan(vals)
    tl.store(out_ptr + idx, result, mask=idx < n)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.size(1)
        out = torch.empty((1, n), device=x.device, dtype=torch.float32)
        _linspace_tan_kernel[(1,)](n, out)
        return out
