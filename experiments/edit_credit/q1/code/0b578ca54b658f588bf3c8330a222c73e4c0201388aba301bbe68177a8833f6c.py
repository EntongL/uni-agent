import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_leakyrelu_clamp_kernel(X, OUT, N_ELEMENTS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = N_ELEMENTS
    # each program handles a contiguous chunk
    chunk = (total + num_progs - 1) // num_progs
    start = pid * chunk
    end = tl.minimum(start + chunk, total)
    for i in range(start, end, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < end
        x = tl.load(X + offs, mask=mask)
        # GELU: x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        c = 0.7978845608028654  # sqrt(2/pi)
        inner = c * (x + 0.044715 * x * x * x)
        gelu = x * 0.5 * (1 + tl.math.tanh(inner))
        # LeakyReLU with default negative_slope=0.01
        leaky = tl.where(gelu > 0, gelu, 0.01 * gelu)
        # clamp to [0, 1]
        result = tl.minimum(tl.maximum(leaky, 0.0), 1.0)
        tl.store(OUT + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        grid = (256,)
        BLOCK_SIZE = 8192
        _gelu_leakyrelu_clamp_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
