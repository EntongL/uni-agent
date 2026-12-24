import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_gelu_kernel(x_ptr, out_ptr, n_elements, clip_value, max_value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    # compute in fp16 to match the device's own GELU accumulation (fp16 GELU)
    x = tl.load(x_ptr + offs, mask=mask)
    cv = tl.full([1], clip_value, tl.float16)
    mv = tl.full([1], max_value, tl.float16)
    x = tl.minimum(tl.maximum(x, cv), mv)
    inner = (0.7978845608028654 * (x + 0.044715 * x * x * x)).to(tl.float16)
    e = tl.exp(-2.0 * inner).to(tl.float16)
    y = (0.5 * x * (1.0 - e)).to(tl.float16) / (1.0 + e)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, max_value):
        super().__init__()
        self.clip_value = clip_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clip_gelu_kernel[grid](
            x, out, n_elements, self.clip_value, self.max_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
