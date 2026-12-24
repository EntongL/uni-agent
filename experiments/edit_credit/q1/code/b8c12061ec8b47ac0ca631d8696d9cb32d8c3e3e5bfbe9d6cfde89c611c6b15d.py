import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_diag_kernel(x_ptr, out_ptr, N: tl.constexpr):
    idx = tl.arange(0, N)
    vals = tl.load(x_ptr + idx)
    tl.store(out_ptr + idx, tl.exp(vals) - 1.0)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.shape[0]
        out = torch.empty(n, device=x.device, dtype=x.dtype)
        _expm1_diag_kernel[(1,)](x, out, N=n)
        return out
