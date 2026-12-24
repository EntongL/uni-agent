import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_silu_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    for it in range(0, (N - base) // BLOCK_SIZE):
        offs = base + it * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(X + offs)
        # symmetric-ratio tanh: (e^x - e^-x) / (e^x + e^-x)
        ex = tl.exp(x)
        emx = tl.exp(-x)
        tanh_x = (ex - emx) / (ex + emx)
        # silu(t) = t / (1 + e^t) == t * sigmoid(t)
        out = tanh_x / (1.0 + tl.exp(tanh_x))
        tl.store(OUT + offs, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _tanh_silu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
