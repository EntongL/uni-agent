import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr, x_stride_m, x_stride_n, n_cols, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    half = n_cols // 2
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < half
    base = x_ptr + pid * x_stride_m + offs_n * x_stride_n
    b = tl.load(base, mask=mask_n, other=0.0)               # first half
    a = tl.load(base + half, mask=mask_n, other=0.0)       # second half
    res = a * tl.sigmoid(b)
    optr = out_ptr + pid * half + offs_n
    tl.store(optr, res, mask=mask_n)


def _glu(x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    batch, n_cols = x.shape
    half = n_cols // 2
    out = torch.empty((batch, half), dtype=x.dtype, device=x.device)
    BLOCK_N = max(16, triton.next_power_of_2(n_cols))
    _glu_kernel[(batch,)](x, out, x.stride(0), x.stride(1), n_cols, BLOCK_N=BLOCK_N)
    return out


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.weight = nn.Parameter(torch.randn(in_features, out_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return _glu(x)
