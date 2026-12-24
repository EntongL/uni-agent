import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(X, Out, H: tl.constexpr, W: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // H
    hh = pid % H
    offs = tl.arange(0, W)
    vals = tl.load(X + (b * H + hh) * W + offs)
    softplus = tl.log(1.0 + tl.exp(vals))
    mish_vals = vals * tl.math.tanh(softplus)
    result = tl.reduce(mish_vals, 0, lambda a, b2: a * b2)
    tl.store(Out + b * H + hh, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        batch = shape[0]
        channels = shape[1]
        height = shape[2]
        width = shape[3]
        out = torch.empty(batch, channels, height, dtype=x.dtype, device=x.device)
        for c in range(channels):
            x_slice = x[:, c, :, :]
            out_slice = out[:, c, :]
            grid = (batch * height,)
            _mish_prod_kernel[grid](x_slice, out_slice, height, width, num_warps=4)
        return out
