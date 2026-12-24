import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_clamp_min_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    isneg = tl.where(tl.math.isneginf(x), 1.0, 0.0)
    result = tl.maximum(isneg, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _isneginf_clamp_min_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
