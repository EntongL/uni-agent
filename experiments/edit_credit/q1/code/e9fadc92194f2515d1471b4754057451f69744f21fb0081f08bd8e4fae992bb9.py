import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_2d(x_ptr, out_ptr, R, C):
    r = tl.program_id(0)
    c = tl.program_id(1)
    base = x_ptr + r * C
    x = tl.load(base + c)
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    denom = tl.sum(e, axis=0)
    sm = e / denom
    tl.store(out_ptr + r * C + c, tl.cos(sm))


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
        grid = (r, c)
        _softmax_cos_2d[grid](x2, out2, r, c)
        out = out2.view_as(x) if x.dim() == 3 else out2
        return out
