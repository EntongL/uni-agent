import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_layernorm_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                           num_rows, input_size, eps,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    # Load the full row
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < input_size
    x = tl.load(x_ptr + row * input_size + cols, mask=mask, other=0.0)

    # Apply triu: zero out elements where row_idx > col_idx
    # x is (num_rows, input_size) = (16, 2080)
    # triu keeps elements where i <= j (row <= col)
    # row index is `row` (0..15), col index is `cols` (0..2079)
    triu_mask = (row <= cols)
    x = tl.where(triu_mask & mask, x, 0.0)

    # LayerNorm over the last dimension (input_size)
    mean = tl.sum(x) / input_size
    diff = x - mean
    var = tl.sum(diff * diff) / input_size
    rstd = 1.0 / tl.sqrt(var + eps)

    # Load weight and bias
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
        num_rows = x.shape[0]
        input_size = self.input_size

        # BLOCK_SIZE must be a power of 2 >= input_size
        # input_size = 2080, next power of 2 = 4096
        BLOCK_SIZE = 4096

        _triu_layernorm_kernel[(num_rows,)](
            x, self.weight, self.bias, out,
            num_rows, input_size, self.normalization_eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
