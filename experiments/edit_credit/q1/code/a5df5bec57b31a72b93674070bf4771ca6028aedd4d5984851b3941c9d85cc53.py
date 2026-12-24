import torch
import triton
import triton.language as tl


@triton.jit
def _log2_remainder_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    x = tl.log2(x)
    # x is in [0,2) for positive x, remainder(x,2) = x - floor(x/2)*2
    q = tl.floor(x * 0.5)
    r = x - q * 2.0
    tl.store(Y + offsets, r, mask=mask)


def _log2_remainder(x: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    x = x.reshape(-1)
    n_elements = x.numel()
    if n_elements == 0:
        return x.view(orig_shape)
    y = torch.empty_like(x)
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _log2_remainder_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return y.view(orig_shape)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _log2_remainder(x)
