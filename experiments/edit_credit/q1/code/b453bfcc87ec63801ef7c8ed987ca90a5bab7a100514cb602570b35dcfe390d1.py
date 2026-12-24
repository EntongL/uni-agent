import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_abs_bias_kernel(x_ptr, bias_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    b = tl.load(bias_ptr + (offs % tl.num_programs(0)), mask=mask)
    # bias is in_features wide; use modulo by in_features passed via bias stride
    result = tl.abs(x / 2.0) + b
    tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _div_abs_bias_kernel2(x_ptr, bias_ptr, out_ptr, n_elements, in_features, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    b = tl.load(bias_ptr + (offs % in_features), mask=mask)
    result = tl.abs(x / 2.0) + b
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, bias_shape: tuple):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n_elements, BLOCK),)
        _div_abs_bias_kernel2[grid](
            x, self.bias, out, n_elements, self.in_features, BLOCK=BLOCK,
        )
        return out
