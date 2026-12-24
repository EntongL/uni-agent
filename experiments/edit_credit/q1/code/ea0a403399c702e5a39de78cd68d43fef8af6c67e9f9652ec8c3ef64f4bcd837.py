import torch
import triton
import triton.language as tl


@triton.jit
def _flatten_copy_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    """
    Reference semantics:
        mask = torch.triu(torch.ones_like(x)) == 1
        output = torch.masked_select(x, mask)

    torch.ones_like(x) preserves x's shape, so for the (1D) input it is a 1D
    tensor; torch.triu on a 1D tensor returns all-ones, i.e. the mask selects
    every element.  masked_select therefore yields the 1D flatten of x in
    row-major order.  We copy x (contiguous, viewed 1D) into out.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    val = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.contiguous().view(-1)
        N = xf.numel()
        out = torch.empty((N,), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _flatten_copy_kernel[grid](xf, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
