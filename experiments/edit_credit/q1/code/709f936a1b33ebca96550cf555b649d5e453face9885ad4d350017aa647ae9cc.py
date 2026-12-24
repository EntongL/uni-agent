import torch
import triton
import triton.language as tl


@triton.jit
def _floor_sinc_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)
    floored = tl.floor(x)
    pi = tl.pi
    deno = pi * floored
    nume = tl.sin(deno)
    sinc_val = tl.where(deno == 0, 1.0, nume / deno)
    tl.store(Y + block_offset, sinc_val, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _floor_sinc_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
