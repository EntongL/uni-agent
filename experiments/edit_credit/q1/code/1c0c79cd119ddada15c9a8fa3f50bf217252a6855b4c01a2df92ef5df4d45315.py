import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_ceil_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    xe = tl.exp(x)
    xc = tl.ceil(xe)
    tl.store(out_ptr + offs, xc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        x = x.contiguous()
        out = out.contiguous()
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _exp_ceil_kernel[grid](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
