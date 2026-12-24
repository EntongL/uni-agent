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

        # input x: (B, 2*half, H, W); output/bias: (B, H, W, half)
        c = idxv % half
        hw_idx = idxv // half
        b = hw_idx // hw
        hwrem = hw_idx % hw

        # Load a/g in the input dtype so the GLU math matches the reference
        # nn.GLU (which operates in the input dtype); compute in fp32 for precision.
        a = tl.load(X + (b * 2 * half + c) * hw + hwrem, mask=mask, other=0.0).to(X.dtype.element_ty)
        g = tl.load(X + (b * 2 * half + half + c) * hw + hwrem, mask=mask, other=0.0).to(X.dtype.element_ty)
        y = (a.to(tl.float32) * tl.sigmoid(g.to(tl.float32)))
        y = y - 2.0 * tl.floor(y / 2.0)
        bias = tl.load(Bias + idxv, mask=mask, other=0.0).to(tl.float32)
        tl.store(Out + idxv, y + bias, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.input_features = input_features
        self.half = input_features // 2
        self.height = bias_shape[0]
        self.width = bias_shape[1]
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        hw = H * W
        total = B * hw * self.half
        out = torch.empty((B, H, W, self.half), device=x.device, dtype=x.dtype)
        grid = (256,)
        _glu_fmod_bias_kernel[grid](
            x, self.bias, out, total, hw, self.half, BLOCK=1024,
        )
        return out
