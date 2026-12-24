import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel(
    X, OUT,
    total_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total_elements
    x = tl.load(X + idx, mask=mask)
    y = tl.math.tanh(x)
    result = tl.where(y >= 0, y, 0.0)
    tl.store(OUT + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 4096
        grid = (triton.cdiv(total, BLOCK),)
        _kernel[grid](x, out, total, BLOCK=BLOCK)
        return out
