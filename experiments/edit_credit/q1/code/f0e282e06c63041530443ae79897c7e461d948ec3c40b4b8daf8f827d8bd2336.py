import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_relu_kernel(X, Out, N_ELEMENTS, BLOCK: tl.constexpr):
    # Fixed grid of 256 programs; each loops over tiles
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    tile_size = (N_ELEMENTS + nprog - 1) // nprog
    start = pid * tile_size
    end = tl.minimum(start + tile_size, N_ELEMENTS)
    for i in range(start, end, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < end
        x = tl.load(X + offs, mask=mask)
        # isinf: value is infinite if abs(x) == inf
        # In Triton, we can check: x == float('inf') or x == float('-inf')
        # Equivalent: abs(x) > large threshold won't work for exact inf
        # Use: x * 0 == 0 is False for inf and NaN, True for finite
        # Actually: inf * 0 = NaN, so (x * 0) != 0 catches inf and NaN
        # Better: use the fact that inf is the only value where x == x and x - x != 0
        # Simplest: check if x is not finite by testing x == inf or x == -inf
        # In Triton we can use: tl.abs(x) == float('inf')
        # But float('inf') may not be available. Let's use a different approach:
        # A value is inf if it's not equal to itself is NaN, not inf.
        # inf: x == x is True, x - x is NaN
        # So: isinf = (x == x) & (x - x != x - x)
        # NaN: x == x is False
        # finite: x - x == 0
        is_nan = (x != x)
        diff = x - x
        is_inf = (~is_nan) & (diff != diff)
        result = tl.where(is_inf, 1.0, 0.0)
        result = tl.maximum(result, 0.0)
        tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = x.numel()
        BLOCK = 4096
        grid = (256,)
        _isinf_relu_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
