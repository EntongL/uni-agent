import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_mul_kernel(X, OUT, TOTAL, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < TOTAL
    vals = tl.load(X + idx, mask=mask)
    result = vals * vals * 2
    tl.store(OUT + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 8192
        grid = (triton.cdiv(total, BLOCK),)
        _square_mul_kernel[grid](x, out, total, BLOCK=BLOCK)
        return out
