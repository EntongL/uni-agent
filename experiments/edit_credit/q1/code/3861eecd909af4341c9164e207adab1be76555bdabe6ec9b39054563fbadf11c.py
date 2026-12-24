import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(x_ptr, out_ptr, N: tl.constexpr):
    i = tl.arange(0, N)
    vals = tl.load(x_ptr + i * N + i)
    tl.store(out_ptr + i, vals)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.squeeze(x)
        n = x.shape[0]
        out = torch.empty((n,), dtype=x.dtype, device=x.device)
        _squeeze_diag_kernel[(1,)](x, out, N=n)
        return out
