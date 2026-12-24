import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(X, Out, HW: tl.constexpr, W: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one (batch, height) pair
    h = HW // W
    b = pid // h
    hh = pid % h
    # load the row of length W along dim=2
    offs = tl.arange(0, W)
    vals = tl.load(X + ((b * HW) + hh) * W + offs)
    # mish: x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
    softplus = tl.log(1.0 + tl.exp(vals))
    mish_vals = vals * tl.math.tanh(softplus)
    result = tl.prod(mish_vals, 0)
    tl.store(Out + b * h + hh, result)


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
            _mish_prod_kernel[grid](x_slice, out_slice, height * width, width, num_warps=4)
        return out
