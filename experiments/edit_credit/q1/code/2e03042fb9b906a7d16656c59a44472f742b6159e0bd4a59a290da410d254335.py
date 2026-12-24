import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu2_kernel(X, W1, W2, Y, C, R, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    rmask = offs < R
    ch = offs // R
    pos = offs % R
    x = tl.load(X + offs, mask=rmask, other=0.0)
    w1 = tl.load(W1 + ch, mask=rmask, other=0.0)
    y1 = tl.where(x > 0, x, x * w1)
    w2 = tl.load(W2 + ch, mask=rmask, other=0.0)
    y2 = tl.where(y1 > 0, y1, y1 * w2)
    tl.store(Y + offs, y2, mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        orig_shape = x.shape
        C = orig_shape[1]
        R = 1
        for d in orig_shape[2:]:
            R *= d
        x2 = x.reshape(C, R).contiguous()
        y = torch.empty_like(x2)
        BLOCK = 1024
        grid = (triton.cdiv(R, BLOCK),)
        _prelu2_kernel[grid](x2, self.prelu1.weight, self.prelu2.weight, y, C, R, BLOCK)
        return y.reshape(orig_shape)
