import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_abs_layernorm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + row * N + cols).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    xhat = x - mean
    var = tl.sum(xhat * xhat, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + cols).to(tl.float32)
    b = tl.load(bias_ptr + cols).to(tl.float32)
    y = xhat * rstd * w + b
    out = tl.abs(y) ** 2
    tl.store(out_ptr + row * N + cols, out.to(out_ptr.dtype.element_ty))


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
        n = x.shape[-1]
        rows = x.numel() // n
        _pow_abs_layernorm_kernel[(rows,)](
            x, self.weight, self.bias, out,
            n, self.eps,
            BLOCK_N=n,
        )
        return out
