import torch
import triton
import triton.language as tl


@triton.jit
def _floor_sigmoid_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    xf = tl.floor(x)
    # sigmoid = 1 / (1 + exp(-xf))
    sig = tl.sigmoid(xf)
    tl.store(OUT + offsets, sig, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (_next_pow2(n_elements) // BLOCK_SIZE,)
        _floor_sigmoid_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
