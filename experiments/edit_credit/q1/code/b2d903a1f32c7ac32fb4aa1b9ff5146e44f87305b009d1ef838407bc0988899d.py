import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(x1, x2, out, w1, b1, w2, b2, eps, C1, C2, HW, BLOCK: tl.constexpr):
    # Fused training-mode BatchNorm2d on x1 and x2, then concat along dim=1.
    # Grid is (C1 + C2, N). pid0 < C1 -> x1 channel, else x2 channel.
    # x1, x2, out, w1, b1, w2, b2 are integer base addresses (data_ptr()).
    pid0 = tl.program_id(0)
    n = tl.program_id(1)
    is_x1 = pid0 < C1
    c1 = pid0
    c2 = pid0 - C1
    if is_x1:
        w = tl.load(w1 + c1).to(tl.float32)
        b = tl.load(b1 + c1).to(tl.float32)
        src = x1 + n * C1 * HW + c1 * HW
        dst = out + n * (C1 + C2) * HW + c1 * HW
    else:
        w = tl.load(w2 + c2).to(tl.float32)
        b = tl.load(b2 + c2).to(tl.float32)
        src = x2 + n * C2 * HW + c2 * HW
        dst = out + n * (C1 + C2) * HW + (C1 + c2) * HW
    # pass 1: batch mean / var over this channel
    s = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        v = tl.load(src + idx, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(v)
        sq += tl.sum(v * v)
    mean = s / HW
    var = sq / HW - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    # pass 2: normalize and write into the concatenated output
    for off in range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        v = tl.load(src + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
        tl.store(dst + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        self.register_buffer('w1', torch.ones(num_features1))
        self.register_buffer('b1', torch.zeros(num_features1))
        self.register_buffer('w2', torch.ones(num_features2))
        self.register_buffer('b2', torch.zeros(num_features2))

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = self.num_features2
        HW = H * W
        BLOCK = 1024
        out = torch.empty((N, C1 + C2, H, W), dtype=x1.dtype, device=x1.device)
        _bn_cat_kernel[(C1 + C2, N)](
            x1.data_ptr(), x2.data_ptr(), out.data_ptr(),
            self.w1.data_ptr(), self.b1.data_ptr(), self.w2.data_ptr(), self.b2.data_ptr(),
            self.eps, C1, C2, HW, BLOCK=BLOCK)
        return out
