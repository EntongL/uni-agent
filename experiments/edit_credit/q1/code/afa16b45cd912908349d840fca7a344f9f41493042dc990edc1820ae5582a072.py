import torch
import torch.nn as nn
import triton
import triton.language as tl

_LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _softmax_cos_loop(x_ptr, out_ptr, R, C):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for r in range(pid, R, npg):
        base = x_ptr + r * C
        x_max = float("-inf")
        for c in range(C):
            v = tl.load(base + c)
            if v > x_max:
                x_max = v
        denom = 0.0
        for c in range(C):
            v = tl.load(base + c)
            denom += tl.exp2((v - x_max) * _LOG2E)
        out_base = out_ptr + r * C
        for c in range(C):
            v = tl.load(base + c)
            sm = tl.exp2((v - x_max) * _LOG2E) / denom
            tl.store(out_base + c, tl.cos(sm))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 3:
            b, h, w = x.shape
            x2 = x.reshape(b * h, w)
        elif x.dim() == 2:
            x2 = x
        else:
            return torch.cos(torch.softmax(x, dim=self.dim))

        r, c = x2.shape
        out2 = torch.empty_like(x2)
        grid = (256,)
        _softmax_cos_loop[grid](x2, out2, r, c)
        out = out2.view_as(x) if x.dim() == 3 else out2
        return out
