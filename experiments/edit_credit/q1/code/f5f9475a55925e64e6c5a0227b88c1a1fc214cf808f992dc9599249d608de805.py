import torch
import triton
import triton.language as tl


@triton.jit
def _tanh_relu_where_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)
    e2x = tl.exp(2.0 * x)
    xt = (e2x - 1.0) / (e2x + 1.0)
    xt = tl.where(xt > 0, xt, tl.zeros_like(xt))
    tl.store(OUT + block_offset, xt, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_relu_where_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
