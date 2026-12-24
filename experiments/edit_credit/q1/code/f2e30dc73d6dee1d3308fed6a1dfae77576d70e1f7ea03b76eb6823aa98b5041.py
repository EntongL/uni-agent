import torch
import triton
import triton.language as tl


@triton.jit
def _log_ge_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    v = tl.log(x)
    out = v >= 0
    tl.store(Y + offs, out, mask=mask)


def _log_ge(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty(x.shape, dtype=torch.bool, device=x.device)
    N = x.numel()
    if N == 0:
        return y
    x = x.contiguous()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    _log_ge_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
    return y


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _log_ge(x)
