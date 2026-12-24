import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_abs_layernorm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    num_rows, cols, eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row * cols + offs).to(tl.float32)
    w = tl.load(weight_ptr + offs).to(tl.float32)
    b = tl.load(bias_ptr + offs).to(tl.float32)
    mean = tl.sum(x, axis=0) / cols
    centered = x - mean
    var = tl.sum(centered * centered, axis=0) / cols
    y = centered / tl.sqrt(var + eps) * w + b
    out = tl.abs(y) * tl.abs(y)
    tl.store(out_ptr + row * cols + offs, out.to(out_ptr.dtype.element_ty))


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
        num_rows = x.shape[0]
        cols = self.normalized_shape
        _pow_abs_layernorm_kernel[(num_rows,)](
            x, self.weight, self.bias, out,
            num_rows, cols, self.eps,
            BLOCK=cols,
        )
        return out
