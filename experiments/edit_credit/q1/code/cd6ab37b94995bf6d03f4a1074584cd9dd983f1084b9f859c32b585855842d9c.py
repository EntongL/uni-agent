import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(X, Bias, Out,
                     M, N,
                     BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)

    # bool any over the row: torch.any is True if any element != 0
    acc = tl.zeros((), dtype=tl.int32)
    for start in range(0, N, BLOCK_N):
        idx = start + offs_n
        m = idx < N
        v = tl.load(X + row * N + idx, mask=m, other=0.0)
        acc += tl.sum(tl.where(v != 0, 1, 0).to(tl.int32))

    any_bool = acc > 0

    bias_val = tl.load(Bias)
    if any_bool:
        xval = 1.0 + bias_val
    else:
        xval = 0.0 + bias_val

    # GELU (erf form) matching nn.GELU() default: 0.5*x*(1+erf(x/sqrt(2)))
    out = 0.5 * xval * (1.0 + tl.erf(xval * 0.70710678118654752440084436210485))

    tl.store(Out + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _any_gelu_kernel[(M,)](x, self.bias, out, M, N, BLOCK_N=BLOCK_N)
        return out
