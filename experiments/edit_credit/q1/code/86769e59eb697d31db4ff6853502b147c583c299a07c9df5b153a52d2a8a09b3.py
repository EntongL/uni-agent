import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_max_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    cx = tl.ceil(x)
    y = tl.maximum(cx, tl.full((), 0.5, dtype=cx.dtype))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        N = x_flat.numel()
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _ceil_max_kernel[grid](x_flat, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
