import torch
import triton
import triton.language as tl


@triton.jit
def _unsq_all_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    val = tl.load(x_ptr + offs, mask=mask)
    # reduce_all over a size-1 (unsqueeze) axis == identity on values;
    # logical non-zero matches torch.all semantics.
    r = (val != 0).to(tl.int1)
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _unsq_all_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
