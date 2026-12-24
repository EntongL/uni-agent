import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_min_kernel(X, Out, MIN_VALUE, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # acos(x) = 2 * asin(sqrt((1 - x) / 2))  (mathematically exact for x in [-1, 1])
    half = 0.5 * (1.0 - x)
    half = tl.maximum(half, 0.0)
    half = tl.minimum(half, 1.0)
    half = tl.sqrt(half)
    v = 2.0 * tl.asin(half)
    v = tl.maximum(v, MIN_VALUE)
    tl.store(Out + offsets, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = float(min_value)

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, out, self.min_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
