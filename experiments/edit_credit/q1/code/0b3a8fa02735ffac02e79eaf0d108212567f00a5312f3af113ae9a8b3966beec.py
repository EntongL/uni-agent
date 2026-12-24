import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(X, BIAS, OUT,
                     in_features, hw,
                     NPROG: tl.constexpr,
                     BF: tl.constexpr, BW: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // NPROG
    t0 = pid % NPROG

    base = X + b * in_features * hw
    out_base = OUT + b * hw

    offs_f = tl.arange(0, BF)
    offs_w = tl.arange(0, BW)
    fmask = offs_f < in_features

    acc = tl.zeros((BW,), dtype=X.dtype.element_ty)
    for it in tl.static_range(32):
        tile = t0 + it * NPROG
        if tile < hw // BW:
            offs = tile * BW + offs_w
            mask = fmask[:, None] & (offs < hw)[None, :]
            ptrs = base + offs_f[:, None] * hw + offs[None, :]
            v = tl.load(ptrs, mask=mask, other=0.0)
            acc += tl.sum(tl.math.tanh(v), axis=0)

    bval = tl.load(BIAS)
    offs = t0 * BW + offs_w
    tl.store(out_base + offs, acc + bval, mask=offs < hw)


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
        tiles = hw // BW
        NPROG = min(tiles, 256)
        grid = (B * NPROG,)
        _tanh_sum_kernel[grid](x2d, self.bias, out2d, F, hw,
                               NPROG=NPROG, BF=BF, BW=BW)
        return out
