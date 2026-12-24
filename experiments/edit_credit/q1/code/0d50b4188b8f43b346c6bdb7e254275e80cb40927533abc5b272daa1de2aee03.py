import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(x1_ptr, x2_ptr, out_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr,
                   eps, C1, C2, HW, BLOCK: tl.constexpr):
    # Single fused kernel: training-mode BatchNorm2d on x1 and x2, then concat along dim=1.
    # Grid is (C1 + C2, N). pid0 selects the feature: < C1 -> x1, else x2.
    pid0 = tl.program_id(0)
    n = tl.program_id(1)
    is_x1 = pid0 < C1
    c1 = pid0
    c2 = pid0 - C1
    w = tl.load(w1_ptr + c1).to(tl.float32) if is_x1 else tl.load(w2_ptr + c2).to(tl.float32)
    b = tl.load(b1_ptr + c1).to(tl.float32) if is_x1 else tl.load(b2_ptr + c2).to(tl.float32)
    if is_x1:
        src = x1_ptr + n * C1 * HW + c1 * HW
        dst = out_ptr + n * (C1 + C2) * HW + c1 * HW
    else:
        src = x2_ptr + n * C2 * HW + c2 * HW
        dst = out_ptr + n * (C1 + C2) * HW + (C1 + c2) * HW
    # first pass: batch mean / var over this channel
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
    # second pass: normalize and write into the concatenated output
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
        dev = x1.device
        out = torch.empty((N, C1 + C2, H, W), dtype=x1.dtype, device=dev)
        HW = H * W
        BLOCK = 1024
        _bn_cat_kernel[(C1 + C2, N)](
            x1, x2, out, self.w1, self.b1, self.w2, self.b2,
            self.eps, C1, C2, HW, BLOCK=BLOCK)
        return out
