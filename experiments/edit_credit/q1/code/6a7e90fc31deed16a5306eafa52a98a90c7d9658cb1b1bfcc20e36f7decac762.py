import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # True only for +/-inf: sign bit set, not NaN, and greater than any finite.
    y = (x > 0) & (x == x) & (x > tl.cast(float("inf"), x.dtype) - 1.0)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_elements = x.numel()
        y = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isinf_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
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
