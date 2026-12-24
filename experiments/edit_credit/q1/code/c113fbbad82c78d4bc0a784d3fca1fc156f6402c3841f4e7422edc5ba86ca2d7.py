import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_pow2_kernel(
    x_ptr,
    out_ptr,
    weight_ptr,
    bias_ptr,
    num_rows,
    N: tl.constexpr,
    eps,
):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + row * N + offs).to(tl.float32)
    mean = tl.sum(x) / N
    centered = x - mean
    var = tl.sum(centered * centered) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + offs).to(tl.float32)
    b = tl.load(bias_ptr + offs).to(tl.float32)
    y = centered * rstd * w + b
    out = y * y
    tl.store(out_ptr + row * N + offs, out.to(x_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        num_rows = x.shape[0]
        _layernorm_pow2_kernel[(num_rows,)](
            x,
            out,
            self.weight,
            self.bias,
            num_rows,
            self.normalized_shape,
            self.eps,
        )
        return out
