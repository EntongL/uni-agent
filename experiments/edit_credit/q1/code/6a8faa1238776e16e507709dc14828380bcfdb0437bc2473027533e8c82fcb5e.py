import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_log1p_kernel(X, OUT, threshold, factor, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    ge = (x >= threshold)  # bool
    # emulate torch.ge(...) * factor : bool promoted to float then scaled
    val = tl.where(ge, factor, 0.0)
    y = tl.log(val + 1.0)  # log1p(val) == log(val + 1)
    tl.store(OUT + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold, factor):
        super().__init__()
        self.threshold = threshold
        self.factor = factor

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 512
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ge_log1p_kernel[grid](x, out, self.threshold, self.factor, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
