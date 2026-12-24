import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_log1p_kernel(X, OUT, threshold, factor, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask)
    ge = (x >= threshold).to(tl.float32)
    y = ge * factor
    val = tl.log(1.0 + y)
    tl.store(OUT + block_off, val, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, threshold, factor):
        super().__init__()
        self.threshold = threshold
        self.factor = factor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ge_log1p_kernel[grid](x, out, self.threshold, self.factor, n_elements,
                               BLOCK_SIZE=BLOCK_SIZE)
        return out
