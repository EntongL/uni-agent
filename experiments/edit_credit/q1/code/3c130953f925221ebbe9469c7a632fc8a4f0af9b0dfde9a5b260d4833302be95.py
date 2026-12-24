import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_kernel(x_ptr, out_ptr, w_ptr, b_ptr, eps, C, HW, BLOCK: tl.constexpr):
    # Training-mode BatchNorm2d for one input tensor (N, C, HW).
    # Grid is (C, N): each program normalizes one (channel, batch) slice.
    c = tl.program_id(0)
    n = tl.program_id(1)
    base = n * C * HW + c * HW
    # pass 1: batch mean / var over this channel
    s = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(v)
        sq += tl.sum(v * v)
    mean = s / HW
    var = sq / HW - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + c).to(tl.float32)
    b = tl.load(b_ptr + c).to(tl.float32)
    # pass 2: normalize and store
    for off in range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
        tl.store(out_ptr + base + idx, y, mask=mask)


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
        y1 = torch.empty_like(x1)
        y2 = torch.empty_like(x2)
        _bn_kernel[(C1, N)](x1, y1, self.w1, self.b1, self.eps, C1, HW, BLOCK=BLOCK)
        _bn_kernel[(C2, N)](x2, y2, self.w2, self.b2, self.eps, C2, HW, BLOCK=BLOCK)
        return [y1, y2]
