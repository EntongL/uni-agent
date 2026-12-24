import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_leakyrelu_clamp_kernel(X, OUT, N_ELEMENTS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = N_ELEMENTS
    chunk = (total + num_progs - 1) // num_progs
    start = pid * chunk
    end = tl.minimum(start + chunk, total)
    for i in range(start, end, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < end
        x = tl.load(X + offs, mask=mask)
        c = 0.7978845608028654
        inner = c * (x + 0.044715 * x * x * x)
        gelu = x * 0.5 * (1 + tl.math.tanh(inner))
        leaky = tl.where(gelu > 0, gelu, 0.01 * gelu)
        result = tl.minimum(tl.maximum(leaky, 0.0), 1.0)
        tl.store(OUT + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        grid = (256,)
        BLOCK_SIZE = 2048
        _gelu_leakyrelu_clamp_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
