import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_pow_tile_kernel(LIN, OUT, R, C, BS: tl.constexpr, EXPO: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BS + tl.arange(0, BS)
    m = offs < (R * C)
    x = tl.load(LIN + offs, mask=m, other=0.0)
    t = tl.math.tanh(x)
    if EXPO == 2:
        r = t * t
    elif EXPO == 3:
        r = t * t * t
    else:
        r = tl.exp(EXPO * tl.log(t))
    tl.store(OUT + offs, r, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.exponent = exponent
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        lin = F.linear(x, self.linear.weight, self.linear.bias)
        R = x.shape[0]
        C = self.out_features
        out = torch.empty_like(lin)
        BS = 1024
        _tanh_pow_tile_kernel[(triton.cdiv(R * C, BS),)](lin, out, R, C, BS=BS, EXPO=self.exponent)
        return out
