import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    lx = tl.log(x)
    cs = tl.cumsum(lx, 0)
    tl.store(Y + offs, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.numel()
        x = x.reshape(-1)
        y = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _log_cumsum_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y.reshape(x.shape)
