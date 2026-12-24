import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    # x has logical shape (n, n); diagonal element i is at offset i*n + i.
    vals = tl.load(x_ptr + offs * (n + 1), mask=mask)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.squeeze(x)
        n = x.shape[0]
        out = torch.empty((n,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(max(1, n))
        _squeeze_diag_kernel[(1,)](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
