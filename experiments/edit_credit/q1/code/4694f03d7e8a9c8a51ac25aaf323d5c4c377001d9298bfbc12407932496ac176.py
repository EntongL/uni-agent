import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_log1p_kernel(X, OUT, threshold, factor, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = X + block_offset
    x = tl.load(block_ptr, mask=block_mask)
    ge = (x >= threshold).to(tl.float32)
    # log1p(v) == log(v + 1); here v = ge * factor
    y = tl.log(ge * factor + 1.0)
    out_ptr = OUT + block_offset
    tl.store(out_ptr, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, threshold, factor):
        super().__init__()
        self.threshold = threshold
        self.factor = factor

    def forward(self, x):
        OUT = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 512
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ge_log1p_kernel[grid](x, OUT, self.threshold, self.factor, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return OUT
