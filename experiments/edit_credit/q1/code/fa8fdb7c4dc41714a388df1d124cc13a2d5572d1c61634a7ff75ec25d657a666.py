import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(X, Bias, Out, total, hw, half, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for idx in range(pid * BLOCK, total, nprog * BLOCK):
        i0 = tl.minimum(idx, total - BLOCK)
        offs = tl.arange(0, BLOCK)
        idxv = i0 + offs
        mask = idxv < total

        o = idxv
        c = o % half
        hw_idx = o // half
        hw_in = idxv // (2 * half)
        b = hw_in // hw
        hwrem = hw_in % hw
        h = hwrem // (hw // half)
        w = hwrem % (hw // half)

        a = tl.load(X + (b * 2 * half + c) * hw + hwrem, mask=mask, other=0.0)
        g = tl.load(X + (b * 2 * half + half + c) * hw + hwrem, mask=mask, other=0.0)
        y = a * tl.sigmoid(g)
        y = y - 2.0 * tl.floor(y / 2.0)
        bias = tl.load(Bias + o, mask=mask, other=0.0)
        tl.store(Out + o, y + bias, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.input_features = input_features
        self.half = input_features // 2
        self.height = bias_shape[0]
        self.width = bias_shape[1]
        self.hw = self.height * self.width
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        total = x.shape[0] * self.height * self.width * self.half
        out = torch.empty((x.shape[0], self.height, self.width, self.half),
                          device=x.device, dtype=x.dtype)
        grid = (256,)
        _glu_fmod_bias_kernel[grid](
            x, self.bias, out, total, self.hw, self.half, BLOCK=1024,
        )
        return out
