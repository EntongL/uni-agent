import torch
import triton
import triton.language as tl


@triton.jit
def _relu_round_kernel(X, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xr = tl.floor(x + 0.5)
    x = tl.where(xr < 0, 0.0, xr)
    tl.store(OUT + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        grid = (1,)
        _relu_round_kernel[grid](x, out, n, BLOCK=8192)
        return out
