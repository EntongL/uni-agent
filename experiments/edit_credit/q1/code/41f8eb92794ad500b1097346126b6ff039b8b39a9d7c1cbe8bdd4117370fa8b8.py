import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(
    X,            # pointer to x, 2D [diag_dim, diag_dim]
    Cond,         # pointer to condition, 1D [diag_dim] bool
    Out,          # pointer to output, 1D [diag_dim]
    diag_val,     # scalar fallback value
    DIAG_DIM,     # length of the diagonal
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < DIAG_DIM
    x_ptrs = X + offs * DIAG_DIM + offs
    d = tl.load(x_ptrs, mask=mask)
    c = tl.load(Cond + offs, mask=mask, other=False)
    result = tl.where(c, d, diag_val)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super().__init__()
        self.diag_dim = diag_dim
        self.diag_val = diag_val

    def forward(self, condition, x):
        N = self.diag_dim
        out = torch.empty(N, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = max(16, triton.next_power_of_2(N))
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _diag_where_kernel[grid](x, condition, out, self.diag_val, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
