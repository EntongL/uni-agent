import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _exp_prelu_kernel(X, W, OUT,
                      lead, C,
                      BLK_C: tl.constexpr):
    pid = tl.program_id(0)
    c0 = pid * BLK_C
    offs_c = c0 + tl.arange(0, BLK_C)
    mask_c = offs_c < C
    w = tl.load(W + offs_c, mask=mask_c, other=0.0)

    for r in range(0, lead):
        base = X + r * C + offs_c
        x = tl.load(base, mask=mask_c, other=0.0)
        ex = tl.exp(x)
        y = tl.where(ex > 0, ex, ex * w)
        tl.store(OUT + r * C + offs_c, y, mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.prelu = nn.PReLU(in_features)

    def forward(self, x):
        x = x.contiguous()
        C = x.shape[-1]
        lead = x.numel() // C
        out = torch.empty_like(x)

        BLK_C = 128
        if C <= BLK_C:
            BLK_C = max(1, triton.next_power_of_2(C))
        grid = (triton.cdiv(C, BLK_C),)

        _exp_prelu_kernel[grid](x, self.prelu.weight, out, lead, C, BLK_C=BLK_C)
        return out
