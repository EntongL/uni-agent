import torch
import torch.nn as nn
import triton
import triton.language as tl


_LOG2E = 1.4426950408889634


@triton.jit
def _log2_tanh_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    LOG2E = 1.4426950408889634
    TWICE_L2E = 2.8853900817779268
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask)
    # y = log2(x) ; tanh(y) = 1 - 2 / (exp2(y * 2*LOG2E) + 1)
    e = tl.exp2(x * TWICE_L2E)
    out = 1.0 - 2.0 / (e + 1.0)
    tl.store(OUT + block_off, out, mask=block_mask)


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_tanh_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
