import torch
import triton
import triton.language as tl


@triton.jit
def _round_relu_kernel(X, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xr = tl.floor(x + 0.5)
    y = tl.where(xr < 0, 0.0, xr)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _round_relu_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
