import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_layernorm_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    input_size, batch_size, eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    # torch.triu on a (batch_size, input_size) 2D tensor zeros out elements
    # where col < row.  So for row `row`, columns 0..row-1 are zeroed.
    # First pass: compute mean and E[x^2] over the triu-masked row.
    total = tl.zeros([1], dtype=tl.float32)
    total_sq = tl.zeros([1], dtype=tl.float32)
    for start in range(0, input_size, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < input_size
        triu_mask = mask & (offs >= row)
        x = tl.load(x_ptr + row * input_size + offs, mask=triu_mask, other=0.0).to(tl.float32)
        total += tl.sum(x)
        total_sq += tl.sum(x * x)
    mean = total / input_size
    var = total_sq / input_size - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    # Second pass: normalize and store.
    for start in range(0, input_size, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < input_size
        triu_mask = mask & (offs >= row)
        x = tl.load(x_ptr + row * input_size + offs, mask=triu_mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd * w + b
        tl.store(out_ptr + row * input_size + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, normalization_eps):
        super().__init__()
        self.input_size = input_size
        self.normalization_eps = normalization_eps
        self.batch_size = 16
        self.weight = nn.Parameter(torch.ones(input_size))
        self.bias = nn.Parameter(torch.zeros(input_size))

    def forward(self, x):
        out = torch.empty_like(x)
        BLOCK = 256
        _triu_layernorm_kernel[(x.shape[0],)](
            x, out, self.weight, self.bias,
            self.input_size, self.batch_size, self.normalization_eps,
            BLOCK=BLOCK,
        )
        return out
