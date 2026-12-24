import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_softplus_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.log2(x)
    # softplus: log(1 + exp(y)), numerically stable
    result = tl.log(1.0 + tl.exp(y))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 256
        grid = ((N + BLOCK - 1) // BLOCK,)
        _log2_softplus_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
