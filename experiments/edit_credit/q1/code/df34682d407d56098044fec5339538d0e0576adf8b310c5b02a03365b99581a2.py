import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_diag_kernel(x_ptr, out_ptr, N: tl.constexpr):
    idx = tl.arange(0, N)
    vals = tl.load(x_ptr + idx)
    e = tl.exp(vals) - 1.0
    row = tl.arange(0, N)[:, None]
    col = tl.arange(0, N)[None, :]
    mask = row == col
    out = tl.where(mask, e[None, :], 0.0)
    tl.store(out_ptr + row * N + col, out)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.shape[0]
        out = torch.empty((n, n), device=x.device, dtype=x.dtype)
        _expm1_diag_kernel[(1,)](x, out, N=n)
        return out
