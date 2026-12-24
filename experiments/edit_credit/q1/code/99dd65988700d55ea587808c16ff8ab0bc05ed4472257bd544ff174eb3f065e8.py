import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_cosine_kernel(x_ptr, y_ptr, out_ptr, R, C, eps, BLOCK: tl.constexpr):
    # x, y are (R, C, C); reduce over the middle dim (size C) -> out (R, C)
    r = tl.program_id(0)
    c = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    mask = offs < C
    base = r * C * C
    x = tl.load(x_ptr + base + offs * C + c, mask=mask, other=0.0)
    y = tl.load(y_ptr + base + offs * C + c, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    dot = tl.sum(x * y)
    norm_x = tl.sqrt(tl.sum(x * x))
    norm_y = tl.sqrt(tl.sum(y * y))
    denom = norm_x * norm_y + eps
    result = dot / denom
    tl.store(out_ptr + r * C + c, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        r, c, _ = x.shape
        out = torch.empty(r, c, dtype=x.dtype, device=x.device)
        _relu_cosine_kernel[(r, c)](x, y, out, r, c, 1e-8, BLOCK=triton.next_power_of_2(c))
        return out
