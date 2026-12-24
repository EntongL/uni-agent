import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        x = tl.where(x > 1.0, 1.0, x)
        x = tl.where(x < -1.0, -1.0, x)
        # Solve sin(t)=x for t in [0, pi] by bisection.
        # sin is monotonically increasing on [0, pi], so the root is unique.
        pi = 3.14159265358979323846
        lo = 0.0
        hi = pi
        for _ in tl.static_range(60):
            mid = (lo + hi) * 0.5
            s = tl.sin(mid)
            # if sin(mid) < x, root is in [mid, hi]; else in [lo, mid]
            lo = tl.where(s < x, mid, lo)
            hi = tl.where(s < x, hi, mid)
        t = (lo + hi) * 0.5
        y = tl.math.tanh(t)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x = x.contiguous()
        out = out.contiguous()
        BLOCK = 1024
        grid = (256,)
        _acos_tanh_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
