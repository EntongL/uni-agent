import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(x_ptr, w_ptr, out_ptr, C, H, W, BLOCK_SIZE: tl.constexpr):
    c = tl.program_id(0)
    b = tl.program_id(1)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < W
    wt = tl.load(w_ptr + c)
    for h in tl.range(H):
        base = ((b * C + c) * H + h) * W
        xp = x_ptr + base + offs
        x = tl.load(xp, mask=mask)
        exp_pos = tl.exp(2.0 * x)
        exp_neg = tl.exp(-2.0 * x)
        t = (exp_pos - exp_neg) / (exp_pos + exp_neg)
        # PReLU uses the sign of the applied (original) input x
        res = tl.where(x > 0, t, wt * t)
        op = out_ptr + base + offs
        tl.store(op, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(W)
        grid = (C, B)
        _tanh_prelu_kernel[grid](x, self.prelu.weight, out, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
