import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_diag_kernel(x_ptr, out_ptr, n):
    pid = tl.program_id(0)
    offs = tl.arange(0, 8)
    mask = offs < n
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    result = tl.exp(vals) - 1.0
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1)
        n = x.shape[0]
        out = torch.empty(n, device=x.device, dtype=x.dtype)
        _expm1_diag_kernel[(1,)](x, out, n)
        return out
