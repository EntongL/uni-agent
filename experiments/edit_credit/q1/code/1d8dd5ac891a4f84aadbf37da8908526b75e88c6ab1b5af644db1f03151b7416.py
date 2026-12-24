import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_hardswish_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = N
    per_prog = (total + num_progs - 1) // num_progs
    start = pid * per_prog
    end = start + per_prog
    if end > total:
        end = total
    for i in range(start, end, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < end
        x = tl.load(X + offs, mask=mask)
        # acos(x) = atan2(sqrt(1 - x^2), x)
        one_minus_x2 = tl.maximum(1.0 - x * x, 0.0)
        a = tl.atan2(tl.sqrt(one_minus_x2), x)
        result = a * tl.minimum(tl.maximum(a + 3, 0), 6) / 6
        tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 4096
        grid = (256,)
        _acos_hardswish_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
