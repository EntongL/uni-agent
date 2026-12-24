import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(x_ptr, out_ptr, N: tl.constexpr):
    # x is (1, 1, N, N); squeeze -> (N, N); diag -> (N,)
    idx = tl.arange(0, N)
    vals = tl.load(x_ptr + idx * N + idx)
    tl.store(out_ptr + idx, vals)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[-1]
        out = torch.empty(n, device=x.device, dtype=x.dtype)
        _squeeze_diag_kernel[(1,)](x, out, N=n)
        return out
