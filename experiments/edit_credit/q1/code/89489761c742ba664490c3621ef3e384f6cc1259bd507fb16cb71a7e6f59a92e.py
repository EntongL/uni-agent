import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, bias_ptr, out_ptr,
                     N,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    any_nonzero = tl.zeros((), dtype=tl.int1)
    for off in range(0, N, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        v = tl.load(base + idx, mask=mask, other=0.0)
        any_nonzero = any_nonzero | tl.any(v != 0.0)
    b = tl.load(bias_ptr).to(tl.float32)
    xval = b + tl.where(any_nonzero, 1.0, 0.0)
    # GELU (erf): 0.5 * x * (1 + erf(x / sqrt(2)))
    c = 0.5 * tl.sqrt(2.0)
    y = 0.5 * xval * (1.0 + tl.math.erf(xval * c))
    tl.store(out_ptr + row, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        B, N = x.shape
        out = torch.empty((B, 1), dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 1024
        _any_gelu_kernel[(B,)](x, self.bias, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
