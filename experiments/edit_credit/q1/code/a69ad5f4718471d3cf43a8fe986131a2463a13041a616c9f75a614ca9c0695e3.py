import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_tanh_kernel(
    x0, x1, x2, out,
    n,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v0 = tl.load(x0 + offs, mask=mask)
    v1 = tl.load(x1 + offs, mask=mask)
    v2 = tl.load(x2 + offs, mask=mask)
    # out shape (3, batch, feat); element (i, batch, feat) is flat i*n + j
    tl.store(out + 0 * n + offs, tl.math.tanh(v0), mask=mask)
    tl.store(out + 1 * n + offs, tl.math.tanh(v1), mask=mask)
    tl.store(out + 2 * n + offs, tl.math.tanh(v2), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, *inputs):
        x0, x1, x2 = inputs
        out = torch.empty((3,) + tuple(x0.shape), dtype=x0.dtype, device=x0.device)
        n = x0.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _stack_tanh_kernel[grid](x0, x1, x2, out, n, BLOCK=BLOCK, num_warps=4)
        return out
