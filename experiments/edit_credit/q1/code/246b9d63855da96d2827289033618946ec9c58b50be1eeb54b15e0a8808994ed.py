import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_add_bias_kernel(x_ptr, bias_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    isinf = tl.abs(x) == float('inf')
    bias = tl.load(bias_ptr + (offs % tl.num_programs(0)), mask=mask)
    # bias has shape (input_dim,), x has shape (batch, input_dim)
    # offs indexes flattened x; column index is offs % input_dim
    result = isinf.to(bias.dtype) + bias
    tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _isinf_add_bias_kernel2(x_ptr, bias_ptr, out_ptr, batch, input_dim, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid
    if row < batch:
        offs = tl.arange(0, BLOCK)
        mask = offs < input_dim
        x = tl.load(x_ptr + row * input_dim + offs, mask=mask)
        isinf = tl.abs(x) == float('inf')
        bias = tl.load(bias_ptr + offs, mask=mask)
        result = isinf.to(bias.dtype) + bias
        tl.store(out_ptr + row * input_dim + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, bias_shape: tuple):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.input_dim = input_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        batch = x.shape[0]
        grid = (batch,)
        _isinf_add_bias_kernel2[grid](
            x, self.bias, out, batch, self.input_dim,
            BLOCK=triton.next_power_of_2(self.input_dim),
        )
        return out
