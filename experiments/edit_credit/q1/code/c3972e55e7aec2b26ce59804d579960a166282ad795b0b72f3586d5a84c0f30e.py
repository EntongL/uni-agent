import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_kernel(X, Weight, Bias, RunningMean, RunningVar, Out,
                 num_features, eps,
                 BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    c = tl.program_id(0)
    n = tl.program_id(1)
    hw = height * width
    # load channel slice [hw]
    off = tl.arange(0, BLOCK_HW)
    mask = off < hw
    x = tl.load(X + ((n * num_features + c) * hw) + off, mask=mask, other=0.0)
    # running stats
    mean = tl.load(RunningMean + c)
    var = tl.load(RunningVar + c)
    w = tl.load(Weight + c)
    b = tl.load(Bias + c)
    inv_std = tl.rsqrt(var + eps)
    y = (x - mean) * inv_std * w + b
    tl.store(Out + ((n * num_features + c) * hw) + off, y, mask=mask)


@triton.jit
def _xor_kernel(BN, Other, Out, total,
                BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < total
    a = tl.load(BN + off, mask=mask, other=0.0).to(tl.int32)
    b = tl.load(Other + off, mask=mask, other=0.0).to(tl.int32)
    r = (a ^ b).to(tl.float32)
    tl.store(Out + off, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.num_features = num_features
        self.other_shape = other_shape
        self.register_buffer('weight', torch.ones(num_features))
        self.register_buffer('bias', torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.other = nn.Parameter(torch.randn(other_shape))
        self._eps = 1e-5
        self._bn = None

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        bn = torch.empty_like(x)
        hw = h * w
        BLOCK_HW = triton.next_power_of_2(hw)
        _bn2d_kernel[(c, n)](
            x, self.weight, self.bias, self.running_mean, self.running_var,
            bn, c, self._eps,
            BLOCK_C=1, BLOCK_HW=BLOCK_HW,
        )
        out = torch.empty_like(x)
        total = n * c * hw
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _xor_kernel[grid](bn, self.other, out, total, BLOCK=BLOCK)
        return out
