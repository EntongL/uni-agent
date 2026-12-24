import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_prelu_2d_kernel(X, W, OUT,
                         C, R,
                         BLK_C: tl.constexpr, BLK_R: tl.constexpr):
    pc = tl.program_id(0)
    pr = tl.program_id(1)
    offs_c = pc * BLK_C + tl.arange(0, BLK_C)
    offs_r = pr * BLK_R + tl.arange(0, BLK_R)
    mask_c = offs_c < C
    mask_r = offs_r < R
    w = tl.load(W + offs_c, mask=mask_c, other=0.0)

    ptr = X + offs_r[:, None] * C + offs_c[None, :]
    x = tl.load(ptr, mask=mask_r[:, None] & mask_c[None, :], other=0.0)
    ex = tl.exp(x)
    y = tl.where(ex > 0, ex, ex * w[None, :])
    tl.store(OUT + offs_r[:, None] * C + offs_c[None, :], y,
             mask=mask_r[:, None] & mask_c[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.prelu = nn.PReLU(in_features)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        C = x.shape[-1]
        if C == 0 or x.numel() == 0:
            return out
        R = x.numel() // C
        BLK_C = 64
        BLK_R = 16
        grid = (triton.cdiv(C, BLK_C), triton.cdiv(R, BLK_R))
        _exp_prelu_2d_kernel[grid](x, self.prelu.weight, out, C, R,
                                   BLK_C=BLK_C, BLK_R=BLK_R)
        return out
