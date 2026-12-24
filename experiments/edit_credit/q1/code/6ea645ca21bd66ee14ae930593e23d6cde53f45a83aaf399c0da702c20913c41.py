import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(X1, X2, Out,
                   HW, C1, C2, eps,
                   BLOCK: tl.constexpr):
    # Single fused kernel: normalize x1 (channels 0..C1-1) and x2 (channels
    # C1..C1+C2-1) per-channel over HW, writing both into one concatenated
    # output of shape (N, C1+C2, HW).  pid splits the two inputs.
    pid = tl.program_id(0)
    if pid < C1:
        c = pid
        base = c * HW
        w = 1.0
        b = 0.0
        X = X1
    else:
        c = pid - C1
        base = (C1 + c) * HW
        w = 1.0
        b = 0.0
        X = X2
    hw = tl.arange(0, BLOCK)
    mask = hw < HW
    x = tl.load(X + c * HW + hw, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x) / HW
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc) / HW
    inv = 1.0 / tl.sqrt(var + eps)
    y = xc * inv * w + b
    tl.store(Out + base + hw, y.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        C1 = self.num_features1
        C2 = self.num_features2
        N, _, H, W = x1.shape
        HW = H * W
        eps = 1e-5
        out = torch.empty((N, C1 + C2, H, W),
                          dtype=x1.dtype, device=x1.device)
        BLOCK = triton.next_power_of_2(HW)
        _bn_cat_kernel[(C1 + C2,)](
            x1, x2, out, HW, C1, C2, eps, BLOCK=BLOCK)
        return out
