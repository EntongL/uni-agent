import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bias_probe_kernel(bias_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    bias = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + row * N + offs, bias, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK), M)
        _bias_probe_kernel[grid](self.bias, out, N, BLOCK=BLOCK)
        return out
