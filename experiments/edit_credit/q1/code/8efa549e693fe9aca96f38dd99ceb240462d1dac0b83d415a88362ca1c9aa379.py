import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_sqrt_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x = tl.sigmoid(x)
    x = tl.sqrt(x)
    tl.store(out_ptr + offsets, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid_size = triton.cdiv(n_elements, BLOCK_SIZE)
        _sigmoid_sqrt_kernel.jit_function.run(
            grid=grid_size,
            warmup=False,
            x=x,
            out=out,
            n_elements=n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
