import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, bias_ptr, out_ptr,
                     N,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + pid * N + offs, mask=mask, other=0.0)
    # torch.any: element-wise != 0, then logical OR reduction over dim
    any_val = tl.max(tl.where(x != 0.0, 1.0, 0.0), axis=0)
    b = tl.load(bias_ptr)
    val = any_val + b
    # nn.GELU default (exact): 0.5 * x * (1 + erf(x / sqrt(2)))
    inv_sqrt2 = 0.70710678118654752440
    erf_val = tl.erf(val * inv_sqrt2)
    out = 0.5 * val * (1.0 + erf_val)
    tl.store(out_ptr + pid, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        N = x.shape[1]
        out = torch.empty(x.shape[0], 1, dtype=torch.float32, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _any_gelu_kernel[(x.shape[0],)](x, self.bias, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
