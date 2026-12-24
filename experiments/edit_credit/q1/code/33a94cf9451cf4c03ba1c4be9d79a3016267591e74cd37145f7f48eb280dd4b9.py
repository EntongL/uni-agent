import torch
import triton
import triton.language as tl


@triton.jit
def _round_clamp_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    r = tl.math.round_rn(x)
    out = tl.where(r < 0, tl.zeros([BLOCK], dtype=r.dtype), r)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _round_clamp_kernel[grid](x, out, n, BLOCK=block)
        return out
