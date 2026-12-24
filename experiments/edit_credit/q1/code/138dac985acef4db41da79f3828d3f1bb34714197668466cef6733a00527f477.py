import torch
import triton
import triton.language as tl


@triton.jit
def _round_nonneg_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    r = tl.round(x)
    y = tl.where(r < 0, tl.zeros((), dtype=r.dtype), r)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        grid = (1,)
        BLOCK = 4096
        _round_nonneg_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
