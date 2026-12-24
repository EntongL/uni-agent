import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_pow2_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    n_rows,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x) / N
    diff = x - mean
    var = tl.sum(diff * diff) / N
    rstd = tl.math.rsqrt(var + eps)
    y = diff * rstd
    w = tl.load(weight_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    out = (y * w + b) ** 2
    tl.store(out_ptr + row * N + cols, out.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_rows = x.shape[0]
        N = self.normalized_shape
        BLOCK_N = triton.next_power_of_2(N)
        _layernorm_pow2_kernel[(n_rows,)](
            x,
            self.weight,
            self.bias,
            out,
            n_rows,
            N,
            self.eps,
            BLOCK_N=BLOCK_N,
        )
        return out
