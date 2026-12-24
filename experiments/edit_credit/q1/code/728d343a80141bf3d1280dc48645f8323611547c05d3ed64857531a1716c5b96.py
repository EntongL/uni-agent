import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_min_kernel(x_ptr, y_ptr, out_ptr, total_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = total_elements
    chunk_size = (total + num_progs - 1) // num_progs
    start = pid * chunk_size
    end = tl.minimum(start + chunk_size, total)
    for i in range(start, end, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < end
        xv = tl.load(x_ptr + offs, mask=mask)
        yv = tl.load(y_ptr + offs, mask=mask)
        # Clamp to avoid exact +-1 which causes issues
        x_clamped = tl.minimum(tl.maximum(xv, -0.9999999), 0.9999999)
        # Use acos(x) = 2*atan(sqrt((1-x)/(1+x))) for x >= 0
        # and acos(x) = pi - 2*atan(sqrt((1+x)/(1-x))) for x < 0
        # For atan, use Newton's method: find a s.t. tan(a) = t
        # a_{n+1} = a_n - (tan(a_n) - t) / (1 + tan(a_n)^2)
        # Initial guess: a_0 = t (good for small t)
        pos_mask = x_clamped >= 0
        arg_pos = (1.0 - x_clamped) / (1.0 + x_clamped)
        arg_neg = (1.0 + x_clamped) / (1.0 - x_clamped)
        arg = tl.where(pos_mask, arg_pos, arg_neg)
        t = tl.sqrt(tl.maximum(arg, 0.0))
        # Newton for atan(t): find a s.t. tan(a) = t
        a = t  # initial guess
        for _ in range(3):
            ta = tl.sin(a) / tl.cos(a)
            a = a - (ta - t) / (1.0 + ta * ta)
        acos_pos = 2.0 * a
        acos_neg = 3.1415926535897932 - 2.0 * a
        acos_x = tl.where(pos_mask, acos_pos, acos_neg)
        result = tl.minimum(acos_x, yv)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 4096
        grid = (256,)
        _acos_min_kernel[grid](x, y, out, total, BLOCK=BLOCK)
        return out
