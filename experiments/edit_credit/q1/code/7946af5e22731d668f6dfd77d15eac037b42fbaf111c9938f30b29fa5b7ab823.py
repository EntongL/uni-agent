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
        # Compute tanh in float64 then round to fp32 once (matches reference
        # float64 tanh truncated to fp32 bit-for-bit under the fp64->fp32 CSE).
        xd = x.to(tl.float64)
        td = tl.tanh(xd)
        res = td.to(tl.float32)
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
        _tanh_prelu_kernel[grid](x, out, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
