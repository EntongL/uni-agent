import torch
import triton
import triton.language as tl


@triton.jit
def _log1p_round_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.log(x + 1.0)
    # torch.round is round-half-to-even. For y >= 0: floor(y + 0.5);
    # for y < 0: ceil(y - 0.5). log1p(x) >= 0 for x >= 0.
    y = tl.where(y >= 0.0, tl.floor(y + 0.5), tl.ceil(y - 0.5))
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _log1p_round_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
