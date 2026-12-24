import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub1_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask, other=0)
    result = tl.cumsum(x, axis=0) - 1
    tl.store(OUT + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1)
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(n_elements)
        grid = (1,)
        _cumsum_sub1_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape) if False else out.reshape_as(x)
