import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_layernorm_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                           input_size, eps,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < input_size
    x = tl.load(x_ptr + row * input_size + cols, mask=mask, other=0.0)

    # Apply triu: zero out elements where row_idx > col_idx
    triu_mask = (row <= cols)
    x = tl.where(triu_mask & mask, x, 0.0)

    # LayerNorm over the last dimension (input_size)
    # Use numerically stable two-moment formula
    sum_x = tl.sum(x)
    mean = sum_x / input_size
    sum_x2 = tl.sum(x * x)
    # var = E[x^2] - mean^2, but clamp to avoid negative due to fp errors
    var = sum_x2 / input_size - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(weight_ptr + cols, mask=mask, other=1.0)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0)

    y = (x - mean) * rstd * w + b
    tl.store(out_ptr + row * input_size + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, normalization_eps):
        super().__init__()
        self.layer_norm = nn.LayerNorm(input_size, eps=normalization_eps)
        self.input_size = input_size
        self.normalization_eps = normalization_eps

    def forward(self, x):
        out = torch.empty_like(x)
        num_rows = x.shape[0]
        input_size = self.input_size
        BLOCK_SIZE = 4096

        _triu_layernorm_kernel[(num_rows,)](
            x, self.layer_norm.weight, self.layer_norm.bias, out,
            input_size, self.normalization_eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
