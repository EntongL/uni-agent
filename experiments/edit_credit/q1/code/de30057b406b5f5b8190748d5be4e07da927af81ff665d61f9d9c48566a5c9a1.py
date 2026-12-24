import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(X, Bias, Out, N, H, W, F, BLOCK: tl.constexpr):
    # X: [B, F, H, W], Bias: [F//2, H, W], Out: [B, F//2, H, W]
    # GLU(dim=1): out = x * sigmoid(y) where x = X[:, :F//2], y = X[:, F//2:]
    # then fmod(out, 2.0) + bias
    pid = tl.program_id(0)
    for off in range(0, N, BLOCK * tl.num_programs(0)):
        idx = pid * BLOCK + off + tl.arange(0, BLOCK)
        mask = idx < N
        # idx is flat index into out [B, F//2, H, W]
        fhw = F // 2
        b = idx // (fhw * H * W)
        rem = idx % (fhw * H * W)
        f = rem // (H * W)
        hw = rem % (H * W)
        # input index for x: b * F * H * W + f * H * W + hw
        in_x = (b * F + f) * H * W + hw
        # input index for y: b * F * H * W + (f + F//2) * H * W + hw
        in_y = (b * F + f + F // 2) * H * W + hw
        xv = tl.load(X + in_x, mask=mask, other=0.0)
        yv = tl.load(X + in_y, mask=mask, other=0.0)
        g = xv * tl.sigmoid(yv)
        # fmod(g, 2.0) = g - 2.0 * trunc(g / 2.0)
        # trunc toward zero: for positive use floor, for negative use ceil
        q = g / 2.0
        trunc_q = tl.where(q >= 0, tl.floor(q), tl.ceil(q))
        g = g - 2.0 * trunc_q
        # bias is [F//2, H, W], index = f * H * W + hw
        bv = tl.load(Bias + f * H * W + hw, mask=mask, other=0.0)
        tl.store(Out + idx, g + bv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, F, H, W = x.shape
        out = torch.empty(B, F // 2, H, W, dtype=x.dtype, device=x.device)
        N = out.numel()
        BLOCK = 1024
        grid = (256,)
        _glu_fmod_bias_kernel[grid](x, self.bias, out, N, H, W, F, BLOCK=BLOCK)
        return out
