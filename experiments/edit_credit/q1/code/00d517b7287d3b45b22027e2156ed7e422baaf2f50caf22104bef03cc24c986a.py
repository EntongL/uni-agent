import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_lt_kernel(x_ptr, out_ptr, n_elements, threshold1, threshold2,
                   BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    ge_mask = x >= threshold1
    lt_mask = x < threshold2
    result = x * ge_mask * lt_mask
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold1, threshold2):
        super().__init__()
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 4096
        grid = (256,)
        _ge_lt_kernel[grid](x, out, n_elements,
                            self.threshold1, self.threshold2,
                            BLOCK=BLOCK, num_warps=8)
        return out
