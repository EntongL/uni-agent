import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(x_ptr, out_ptr, total, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    # x has shape (1,1,n,n); squeeze -> (n,n); diagonal element i is at
    # flat offset i*n + i (leading 1s contribute stride 1).
    vals = tl.load(x_ptr + offs * (n + 1), mask=mask)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.shape
        # x is (1, 1, n, n)
        n = s[2]
        out = torch.empty((n,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1
        while BLOCK_SIZE < n:
            BLOCK_SIZE = BLOCK_SIZE * 2
        _squeeze_diag_kernel[(1,)](x, out, n, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
