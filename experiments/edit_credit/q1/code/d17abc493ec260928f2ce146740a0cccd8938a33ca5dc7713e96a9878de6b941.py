import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_layernorm_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    input_size, eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < input_size
    x = tl.load(x_ptr + row * input_size + cols, mask=mask, other=0.0)
    # zero out lower triangle (keep diagonal and upper)
    x = tl.where(cols >= row, x, 0.0)
    mean = tl.sum(x) / input_size
    diff = x - mean
    var = tl.sum(diff * diff) / input_size
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + cols, mask=mask, other=1.0)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0)
    y = diff * rstd * w + b
    tl.store(out_ptr + row * input_size + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, normalization_eps):
        super().__init__()
        self.input_size = input_size
        self.normalization_eps = normalization_eps
        self.weight = nn.Parameter(torch.ones(input_size))
        self.bias = nn.Parameter(torch.zeros(input_size))

    def forward(self, x):
        out = torch.empty_like(x)
        BLOCK = 128
        grid = (x.shape[0],)
        _triu_layernorm_kernel[grid](
            x, out, self.weight, self.bias,
            self.input_size, self.normalization_eps,
            BLOCK=BLOCK,
        )
        return out
