import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_clamp_min_kernel(X, OUT, clamp_min_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    base = pid * BLOCK_SIZE
    for start in range(base, n_elements, npg * BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(X + offsets, mask=mask)
        xt = tl.math.tanh(x)
        xt = tl.maximum(xt, clamp_min_value)
        tl.store(OUT + offsets, xt, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, clamp_min_value):
        super().__init__()
        self.clamp_min_value = clamp_min_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (256,)
        _tanh_clamp_min_kernel[grid](x, out, self.clamp_min_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
