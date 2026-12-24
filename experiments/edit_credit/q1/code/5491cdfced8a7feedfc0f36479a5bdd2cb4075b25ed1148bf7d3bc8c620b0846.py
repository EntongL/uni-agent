import torch
import triton
import triton.language as tl


@triton.jit
def _log2_fmod_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    lx = tl.log2(x)
    r = lx - tl.floor(lx / 2.0) * 2.0
    tl.store(Y + offs, r, mask=mask)


def _numel(t: torch.Tensor) -> int:
    n = 1
    for s in t.shape:
        n *= s
    return n


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = _numel(x)
        y = torch.empty_like(x)
        if n == 0:
            return y
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _log2_fmod_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
