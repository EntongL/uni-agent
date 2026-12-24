import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_logsumexp_kernel(X, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK)
    vals = tl.load(X + base + offs)
    # acos(x) = pi/2 - asin(x); asin(x) = atan(x / sqrt(1 - x*x))
    one_minus_x2 = 1.0 - vals * vals
    sqrt_val = tl.sqrt(one_minus_x2)
    asin_val = tl.atan(vals / sqrt_val)
    acos_val = 1.5707963267948966 - asin_val
    m = tl.max(acos_val)
    exp_vals = tl.exp(acos_val - m)
    result = m + tl.log(tl.sum(exp_vals))
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        n = x.shape[1]
        _acos_logsumexp_kernel[(x.shape[0],)](x, out, n, BLOCK=n)
        return out
