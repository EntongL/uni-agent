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
    offs = tl.arange(0, BLOCK)
    mask = offs < input_size
    # Build triu mask: for row `row`, zero out columns < row.
    # Use a 2D approach: create a vector of column indices and compare
    # against the row index broadcast as a 1-element tensor.
    row_vec = tl.full([BLOCK], row, dtype=tl.int32)
    triu_mask = mask & (offs >= row_vec)
    x = tl.load(x_ptr + row * input_size + offs, mask=triu_mask, other=0.0).to(tl.float32)
    mean = tl.sum(x) / input_size
    var = tl.sum(x * x) / input_size - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = (x - mean) * rstd * w + b
    tl.store(out_ptr + row * input_size + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, normalization_eps):
        super().__init__()
        self.input_size = input_size
        self.normalization_eps = normalization_eps
        self.weight = nn.Parameter(torch.ones(input_size))
        self.bias = nn.Parameter(torch.zeros(input_size))

    def forward(self, x):
        out = torch.empty_like(x)
        BLOCK = 256
        _triu_layernorm_kernel[(x.shape[0],)](
            x, out, self.weight, self.bias,
            self.input_size, self.normalization_eps,
            BLOCK=BLOCK,
        )
        return out
