import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    x1, x2,
    out,
    eps,
    C1, C2, HW,
    BLOCK_HW: tl.constexpr,
):
    pid = tl.program_id(0)
    C = C1 + C2
    b = pid // C
    c = pid % C
    if c < C1:
        base = x1 + (b * C1 + c) * HW
    else:
        base = x2 + (b * C2 + (c - C1)) * HW

    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW
    v = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(v) / HW
    diff = v - mean
    var = tl.sum(diff * diff) / HW
    rstd = 1.0 / tl.sqrt(var + eps)
    y = diff * rstd

    out_base = out + (b * C + c) * HW
    tl.store(out_base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        out = torch.empty((B, C1 + C2, H, W), device=x1.device, dtype=x1.dtype)
        BLOCK_HW = 1024
        grid = (B * (C1 + C2),)
        _bn_cat_kernel[grid](
            x1, x2, out,
            self.eps,
            C1, C2, HW,
            BLOCK_HW=BLOCK_HW,
        )
        return out
