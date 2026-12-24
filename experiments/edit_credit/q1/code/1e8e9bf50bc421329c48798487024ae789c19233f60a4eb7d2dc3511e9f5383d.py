import torch
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(x_ptr, out_ptr, n, block: tl.constexpr):
    # x is a contiguous row-major square matrix of side n; write its diagonal.
    offs = tl.arange(0, block)
    mask = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs * n + offs, mask=mask), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.numel()
        a = torch.diag(torch.diag(torch.reshape(x, (n, n))))
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        _diag_kernel[(1,)](a, out, n, 4)
        return out
