import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(x_ptr, out_ptr, C, H, W, BLOCK_SIZE: tl.constexpr):
    c = tl.program_id(0)
    b = tl.program_id(1)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < W
    for h in tl.range(H):
        base = ((b * C + c) * H + h) * W
        xp = x_ptr + base + offs
        x = tl.load(xp, mask=mask)
        # tanh(x) = sign(x) * tanh(|x|);  tanh(|x|) = (e-1)/(e+1), e = exp(2|x|).
        # Compute tanh(|x|) on the well-conditioned side (e>1) and negate for
        # x<0;  x==0 short-circuits to exactly 0.  Pure fp32 libm exp.
        ax = tl.abs(x)
        tpos = tl.exp(2.0 * ax)
        tpos = (tpos - 1.0) / (tpos + 1.0)
        t = tl.where(x < 0.0, -tpos, tpos)
        t = tl.where(x == 0.0, 0.0, t)
        op = out_ptr + base + offs
        tl.store(op, t, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(W)
        grid = (C, B)
        _tanh_prelu_kernel[grid](x, out, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
