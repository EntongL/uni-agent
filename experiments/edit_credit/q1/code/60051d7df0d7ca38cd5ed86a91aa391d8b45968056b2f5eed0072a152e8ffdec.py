import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_gelu_kernel(x_ptr, bias_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    b = tl.load(bias_ptr + (offs % tl.num_programs(0) * 0 + offs), mask=mask)
    # bias is 1-D of length input_size; x is (batch, input_size) row-major.
    # offs % input_size gives the column index.
    # We pass input_size via a separate constant to avoid magic numbers.
    y = x + b
    # GELU (tanh approximation matches torch F.gelu default? No, default is erf).
    # Use erf-based GELU to match torch F.gelu default.
    out = 0.5 * y * (1.0 + tl.math.erf(y * 0.7071067811865476))
    tl.store(out_ptr + offs, out, mask=mask)


@triton.jit
def _add_gelu_kernel2(x_ptr, bias_ptr, out_ptr, n_elements, input_size, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    col = offs % input_size
    b = tl.load(bias_ptr + col, mask=mask)
    y = x + b
    out = 0.5 * y * (1.0 + tl.math.erf(y * 0.7071067811865476))
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _add_gelu_kernel2[grid](
            x, self.bias, out, n_elements, self.input_size, BLOCK=BLOCK,
        )
        return out
