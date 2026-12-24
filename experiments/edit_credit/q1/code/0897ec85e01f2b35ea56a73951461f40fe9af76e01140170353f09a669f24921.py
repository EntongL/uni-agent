import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_isinf_kernel(X_ptr, OUT_ptr, divisor,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X_ptr + offsets)
    y = x / divisor
    inf_val = float('inf')
    res = (y == inf_val) | (y == -inf_val)
    tl.store(OUT_ptr + offsets, res)


class ModelNew(nn.Module):
    def __init__(self, divisor, threshold):
        super().__init__()
        self.divisor = divisor
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _div_isinf_kernel[grid](x, out, self.divisor, BLOCK_SIZE=BLOCK_SIZE)
        return out
