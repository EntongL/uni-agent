import torch
import triton
import triton.language as tl


@triton.jit
def _rawlog2_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.log2(x)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.numel()
        if n == 0:
            return x.new_empty(x.shape)
        xc = x.contiguous()
        out = torch.empty_like(xc)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _rawlog2_kernel[grid](xc, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out.view_as(x)
