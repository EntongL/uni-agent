import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    # y = tanh(acos(x))
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        # clamp into the domain of acos
        x = tl.where(x > 1.0, 1.0, x)
        x = tl.where(x < -1.0, -1.0, x)
        # acos(x) = atan2(sqrt(1 - x^2), x), computed in the safe half-plane
        r = tl.sqrt(tl.maximum(1.0 - x * x, 0.0))
        absx = tl.abs(x)
        absy = tl.abs(r)
        t = tl.where(absx > 0.0, absy / tl.where(absx > 0.0, absx, 1.0), 0.0)
        t2 = t * t
        term = t
        s = t
        for _ in range(16):
            term = -term * t2
            s = s + term
        ang = tl.where(x < 0.0, 1.5707963267948966 - s, s)
        # tanh(ang), ang in [0, pi]; stable via exp(-2a)
        e = tl.exp(-2.0 * ang)
        out = (1.0 - e) / (1.0 + e)
        tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _acos_tanh_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
