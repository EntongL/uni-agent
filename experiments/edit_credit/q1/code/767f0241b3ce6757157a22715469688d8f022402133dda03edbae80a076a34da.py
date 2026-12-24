import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, R, C, dim, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if dim == 1:
        r = pid // C
        c0 = (pid % C) * BLOCK
        offs = c0 + tl.arange(0, BLOCK)
        mask = offs < C
        x = tl.load(X + r * C + offs, mask=mask, other=float('-inf'))
        m = tl.max(x, 0)
        e = tl.exp(x - m)
        s = tl.sum(e, 0)
        y = e / s
        tl.store(Y + r * C + offs, y, mask=mask)
    else:
        r0 = pid * BLOCK
        c = pid // R
        offs = r0 + tl.arange(0, BLOCK)
        mask = offs < R
        x = tl.load(X + offs * C + c, mask=mask, other=float('-inf'))
        m = tl.max(x, 0)
        e = tl.exp(x - m)
        s = tl.sum(e, 0)
        y = e / s
        tl.store(Y + offs * C + c, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        dim = self.input_shape
        x = x.contiguous()
        y = torch.empty_like(x)
        R, C = x.shape
        if dim == 1:
            BLOCK = triton.next_power_of_2(C)
            grid = (R * C,)
        else:
            BLOCK = triton.next_power_of_2(R)
            grid = (triton.cdiv(R, BLOCK) * C,)
        _softmax_kernel[grid](x, y, R, C, dim, BLOCK=BLOCK)
        return y
