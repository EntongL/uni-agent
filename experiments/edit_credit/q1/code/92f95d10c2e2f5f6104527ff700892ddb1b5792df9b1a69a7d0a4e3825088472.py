import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_remainder_kernel(x_ptr, out_ptr, n_elements, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sigmoid(x)
    d = tl.full([1], divisor, dtype=s.dtype)
    r = s - tl.floor(s / d) * d
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, divisor: int) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _sigmoid_remainder_kernel[grid](x, out, n_elements, divisor, BLOCK=BLOCK)
        return out
