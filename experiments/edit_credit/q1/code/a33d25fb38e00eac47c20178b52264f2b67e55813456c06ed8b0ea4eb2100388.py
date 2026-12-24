import torch
import triton
import triton.language as tl


@triton.jit
def _log2_fmod2_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    logx = tl.log2(x)
    # fmod(logx, 2.0): r = logx - floor(logx) * 2, sign of r == sign of logx
    r = logx - tl.floor(logx) * 2.0
    r = tl.where(logx < 0, -r, r)
    tl.store(OUT + offs, r, mask=mask)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        if n == 0:
            return out
        x = x.contiguous()
        out = out.contiguous()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _log2_fmod2_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out.view_as(x)
