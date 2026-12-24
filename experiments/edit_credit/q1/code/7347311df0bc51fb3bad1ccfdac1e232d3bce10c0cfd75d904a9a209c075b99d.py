import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask)
    xc = tl.ceil(x)
    tl.store(Y + block_off, xc, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        x_ = x.reshape(-1)
        y_ = y.reshape(-1)
        n_elements = x_.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ceil_kernel[grid](x_, y_, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
