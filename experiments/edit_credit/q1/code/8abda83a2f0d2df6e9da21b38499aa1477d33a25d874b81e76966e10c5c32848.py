import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _double_prelu_kernel(x_ptr, w1_ptr, w2_ptr, out_ptr,
                         C, R,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < C * R

    c = offs // R
    r = offs % R

    x = tl.load(x_ptr + c * R + r, mask=mask, other=0.0)
    w1 = tl.load(w1_ptr + c, mask=mask, other=0.0)
    y = tl.where(x > 0, x, w1 * x)

    w2 = tl.load(w2_ptr + c, mask=mask, other=0.0)
    z = tl.where(y > 0, y, w2 * y)

    tl.store(out_ptr + c * R + r, z, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        w1 = self.prelu1.weight
        w2 = self.prelu2.weight

        shape = x.shape
        C = shape[1]
        R = 1
        for i in range(2, x.dim()):
            R *= shape[i]

        x2d = x.reshape(C, R)
        out = torch.empty_like(x2d)

        total = C * R
        BLOCK = 128
        grid = (triton.cdiv(total, BLOCK),)
        _double_prelu_kernel[grid](x2d, w1, w2, out, C, R, BLOCK=BLOCK)

        return out.reshape(shape)
