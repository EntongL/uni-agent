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
    is_inf = (x * x) == float("inf")
    tl.store(Y + offs, is_inf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.numel()
        y = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        grid = (triton.cdiv(n, 1024),)
        _isinf_kernel[grid](x, y, n, BLOCK_SIZE=1024)
        return y


def get_inputs():
    batch_size = 16
    channels = 3
    height = 64
    width = 64
    x = torch.randn(batch_size, channels, height, width)
    x[0, 0, 0, 0] = float("inf")
    return [x]


def get_init_inputs():
    return []
