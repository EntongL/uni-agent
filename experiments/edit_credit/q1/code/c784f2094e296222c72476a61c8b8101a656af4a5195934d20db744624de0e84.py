import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_log10_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))
    # log10: log(x) / log(10)
    result = tl.log(sp) / tl.log(10.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _softplus_log10_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
