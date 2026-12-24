import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_relu_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.maximum(-x, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x.contiguous()
        out = torch.empty_like(x_in)
        n_elem = x_in.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _neg_relu_kernel[grid](x_in, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
