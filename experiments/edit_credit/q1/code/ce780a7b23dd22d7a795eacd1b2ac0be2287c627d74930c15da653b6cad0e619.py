import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_gelu_kernel(x_ptr, out_ptr, n_elements, clip_value, max_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, clip_value), max_value)
    # GELU tanh approximation (matches nn.GELU default / PyTorch torch.ops.aten.gelu)
    k = 0.7978845608028654
    inner = k * (x + 0.044715 * x * x * x)
    result = 0.5 * x * (1.0 + tl.math.tanh(inner))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, max_value):
        super().__init__()
        self.clip_value = clip_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _clip_gelu_kernel[grid](
            x, out, n_elements, self.clip_value, self.max_value, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
