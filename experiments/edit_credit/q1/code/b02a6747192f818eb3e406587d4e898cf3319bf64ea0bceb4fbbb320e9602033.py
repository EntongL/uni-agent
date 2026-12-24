import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(x_ptr, out_ptr, N: tl.constexpr):
    # x is (1, 1, N, N); squeeze -> (N, N); diag -> (N,)
    offs = tl.arange(0, N)
    vals = tl.load(x_ptr + offs * N + offs)
    tl.store(out_ptr + offs, vals)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[2]
        out_shape = (n,)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        _squeeze_diag_kernel[(1,)](x, out, N=n)
        return out
