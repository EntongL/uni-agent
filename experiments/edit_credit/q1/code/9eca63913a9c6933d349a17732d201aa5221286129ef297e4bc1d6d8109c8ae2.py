import torch
import triton
import triton.language as tl


@triton.jit
def _relu_tanh_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(X + block_index, mask=block_mask)
    xt = tl.math.tanh(x)
    res = tl.where(xt > 0, xt, tl.zeros_like(xt))
    tl.store(OUT + block_index, res, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE: tl.constexpr = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_tanh_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
