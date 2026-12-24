import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    vals = tl.load(x_ptr + offs * (n + 1), mask=mask)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.squeeze(x)
        if x.dim() == 0:
            return x.reshape(1)
        n = x.shape[0]
        out = torch.empty((n,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(n)
        _squeeze_diag_kernel[(1,)](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
