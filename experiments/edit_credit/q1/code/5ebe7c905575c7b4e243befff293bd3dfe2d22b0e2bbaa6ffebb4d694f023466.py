import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select(x_ptr, min_value, mask_value, out_ptr, n, nprog, per, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    s = pid * per
    e = tl.minimum(s + per, n)
    b = s
    while b < e:
        offs = b + tl.arange(0, BLOCK_SIZE)
        m = offs < e
        x = tl.load(x_ptr + offs, mask=m, other=float('-inf'))
        x = tl.maximum(x, min_value)
        sel = (x == mask_value).to(tl.int32)
        tl.store(out_ptr + pid * per + (tl.cumsum(sel, 0) - sel), x, mask=m & (sel == 1))
        b += BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        n = x.numel()
        out = torch.empty(n, device=x.device, dtype=x.dtype)
        if n > 0:
            nprog = 1
            per = n
            if n > 16384:
                nprog = 4
                per = (n + 3) // 4
            _clamp_min_masked_select[(nprog,)](x, self.min_value, self.mask_value, out, n, nprog, per,
                                               BLOCK_SIZE=1024)
        return out
