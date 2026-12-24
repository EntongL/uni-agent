import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dbg_kernel(x_ptr, o_one, o_l2, o_ln, o_cos, o_cos2, n, B: tl.constexpr):
    i = tl.arange(0, B)
    m = i < n
    x = tl.load(x_ptr + i, mask=m)
    one = 1.0 + x
    l2 = tl.log2(one)
    ln = l2 * 1.4426950408889634
    c1 = tl.cos(ln)
    c2 = tl.cos(l2)
    tl.store(o_one + i, one, mask=m)
    tl.store(o_l2 + i, l2, mask=m)
    tl.store(o_ln + i, ln, mask=m)
    tl.store(o_cos + i, c1, mask=m)
    tl.store(o_cos2 + i, c2, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        o_one = torch.empty_like(x)
        o_l2 = torch.empty_like(x)
        o_ln = torch.empty_like(x)
        o_cos = torch.empty_like(x)
        o_cos2 = torch.empty_like(x)
        _dbg_kernel[(1,)](x, o_one, o_l2, o_ln, o_cos, o_cos2, n, B=16)
        # return o_cos as the (wrong) output; intermediates carried in list
        return [o_cos, o_ln, o_l2, o_one, o_cos2]
