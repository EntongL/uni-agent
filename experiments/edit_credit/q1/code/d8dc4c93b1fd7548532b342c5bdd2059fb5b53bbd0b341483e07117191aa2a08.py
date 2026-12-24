import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_silu_kernel(x_ptr, out_ptr, n_elements, threshold, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # SiLU(x) = x * sigmoid(x)
    silu = x * tl.sigmoid(x)
    eq = (x == threshold).to(silu.dtype)
    out = silu * eq
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _masked_silu_kernel[grid](x, out, n_elements, self.threshold, BLOCK_SIZE=BLOCK_SIZE)
        return out
