import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x is logically squeezed to a 2D (N, N) matrix; extract the diagonal.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + offs * N + offs, mask=mask)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.squeeze(x)
        N = x.shape[0]
        out = torch.empty(N, dtype=x.dtype, device=x.device)
        block = 1
        while block < N:
            block *= 2
        _squeeze_diag_kernel[(1,)](x, out, N, BLOCK=block)
        return out
