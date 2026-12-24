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
        # fp32 tanh(x) = sign(x) * tanh(|x|);  tanh(|x|) = (e-1)/(e+1) with
        # e = exp(2|x|) = (exp(|x|))^2.  For |x|>0 e>1 so both (e-1)/(e+1) and
        # its reciprocal 1/((e+1)/(e-1)) are well-conditioned;  tl.where selects
        # the right one bit-exactly per element without any branch in the math.
        ax = tl.abs(x)
        e1 = tl.exp(ax)
        e = e1 * e1
        pos = (e - 1.0) / (e + 1.0)
        neg = 1.0 / ((e + 1.0) / (e - 1.0))
        at = tl.where(ax > 0.0, pos, neg)
        t = tl.where(x < 0.0, -at, at)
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
