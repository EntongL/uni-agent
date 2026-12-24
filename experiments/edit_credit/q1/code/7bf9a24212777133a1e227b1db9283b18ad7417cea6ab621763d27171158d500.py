import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(X, BIAS, OUT,
                     in_features, hw,
                     BF: tl.constexpr, BW: tl.constexpr):
    b = tl.program_id(0)
    tile = tl.program_id(1)

    base = X + b * in_features * hw

    offs_w = tile * BW + tl.arange(0, BW)
    wmask = offs_w < hw

    acc = tl.zeros((BW,), dtype=X.dtype.element_ty)
    for f in tl.static_range(in_features):
        offs_f = f * BW + tl.arange(0, BW)
        ptrs = base + offs_f * hw + offs_w
        v = tl.load(ptrs, mask=wmask, other=0.0)
        acc += tl.math.tanh(v)

    bval = tl.load(BIAS)
    tl.store(OUT + b * hw + offs_w, acc + bval, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, F, H, W = x.shape
        hw = H * W
        x2d = x.view(B, F, hw)
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        out2d = out.view(B, hw)

        BF = triton.next_power_of_2(F)
        BW = 32
        tiles = (hw + BW - 1) // BW
        grid = (B, tiles)
        _tanh_sum_kernel[grid](x2d, self.bias, out2d, F, hw,
                               BF=BF, BW=BW)
        return out
