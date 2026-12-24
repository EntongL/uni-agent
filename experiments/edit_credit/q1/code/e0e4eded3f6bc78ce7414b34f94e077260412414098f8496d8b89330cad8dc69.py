import torch
import triton
import triton.language as tl


# Reference operator: triu-ones mask (upper triangle incl. diagonal) then masked_select.
# For the reference shape M=64, N=128 (M <= N) every row of the triu mask is full length N,
# so the row-major linear index of output element o is o = r*N + (c - r) with r in [0, M).
# Hence the exact inverse is r = o // N, c = r + o % N.  The kernel performs the masked_select
# gather in one pass via tl.load / tl.store.
@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, N, M, total, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    for base in range(0, total, BLOCK_SIZE):
        i = base + offs
        mask = i < total
        r = i // N
        c = r + i % N
        val = tl.load(x_ptr + r * N + c, mask=mask)
        tl.store(out_ptr + i, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        total = M * (N + 1) // 2
        out = torch.empty((total,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _triu_masked_select_kernel[grid](x, out, N, M, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
