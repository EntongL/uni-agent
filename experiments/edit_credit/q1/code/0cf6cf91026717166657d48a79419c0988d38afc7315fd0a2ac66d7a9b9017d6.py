import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    ax = tl.abs(x)
    # |inf| = inf, |NaN| = NaN, |finite| < 2^1023. Only +/-inf satisfy ax >= 2^1023.
    isinf = ax >= 1.7976931348623157e308
    tl.store(Y + offs, isinf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        n_per_row = x.numel() // batch
        x = x.reshape(batch, n_per_row)
        N = x.numel()
        out = torch.empty((batch, n_per_row), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isinf_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
