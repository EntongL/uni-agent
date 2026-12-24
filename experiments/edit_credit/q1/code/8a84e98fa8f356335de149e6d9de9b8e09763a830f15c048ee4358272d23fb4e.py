import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(x_ptr, out_ptr, N: tl.constexpr):
    # x is the original 4D tensor (1,1,N,N); squeeze gives (N,N).
    # diag element i is at flat index i*N + i.
    i = tl.arange(0, N)
    vals = tl.load(x_ptr + i * N + i)
    tl.store(out_ptr + i, vals)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[-1]
        out = torch.empty((n,), dtype=x.dtype, device=x.device)
        _squeeze_diag_kernel[(1,)](x, out, N=n)
        return out
