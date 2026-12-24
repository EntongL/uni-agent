import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    """Inclusive prefix sum over the (1D) vector, then subtract 1."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    inc = tl.cumsum(x, axis=0)
    tl.store(out_ptr + offs, inc - 1.0, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x, dtype=self.dtype)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _cumsum_sub_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
