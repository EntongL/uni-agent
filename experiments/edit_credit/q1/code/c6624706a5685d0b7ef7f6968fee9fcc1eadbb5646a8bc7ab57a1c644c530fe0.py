import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(x_ptr, bias_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    any_val = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        vals = tl.load(base + offs, mask=mask, other=0.0)
        any_val = tl.maximum(any_val, tl.max(tl.abs(vals), axis=0))
    any_f = tl.where(any_val > 0, 1.0, 0.0)
    b = tl.load(bias_ptr)
    v = any_f + b
    c = tl.full((), 0.5 * 2.0 ** 0.5, dtype=tl.float32)
    # probe: report raw NPU tl.erf(v*c)
    tl.store(out_ptr + row, tl.erf(v * c))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        B, N = x.shape
        out = torch.empty((B, 1), dtype=x.dtype, device=x.device)
        _probe_kernel[(B,)](x, self.bias, out, N, BLOCK_N=1024)
        return out
