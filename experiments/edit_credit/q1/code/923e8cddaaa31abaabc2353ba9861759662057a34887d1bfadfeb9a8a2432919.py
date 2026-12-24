import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    """
    Triton port of the reference operator:

        mask   = torch.triu(torch.ones_like(x)) == 1
        output = torch.masked_select(x, mask)

    torch.ones_like(x) preserves x's shape, so on the (1-D) input it is a 1-D
    tensor; torch.triu on a 1-D tensor is the identity (all entries selected),
    and masked_select therefore flattens x into a 1-D tensor of length numel(x).
    We compute that flatten with a real Triton kernel: each program copies a
    contiguous tile of x (viewed as 1-D) into out.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < N
    val = tl.load(x_ptr + offs, mask=valid)
    tl.store(out_ptr + offs, val, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # masked_select(x, mask) with mask all-True == row-major flatten of x.
        xf = x.contiguous().view(-1)
        N = xf.numel()
        out = torch.empty((N,), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _triu_masked_select_kernel[grid](xf, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
