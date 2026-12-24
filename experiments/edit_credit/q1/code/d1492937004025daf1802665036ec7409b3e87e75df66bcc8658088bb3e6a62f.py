import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_forward_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    w1, b1, w2, b2,
    batch_size,
    f1,
    f2,
    hw,
    eps,
    N: tl.constexpr,
):
    # Single launch handles both BNs. Grid = f1 + f2 programs.
    # c in [0, f1): channel of x1. c in [f1, f1+f2): channel of x2 (local c2 = c - f1).
    c = tl.program_id(0)
    total_channels = f1 + f2
    out_channel_stride = total_channels * hw  # per-batch stride in out
    if c < f1:
        in_ptr = x1_ptr
        in_channel_stride = f1 * hw
        local_c = c
        w = tl.load(w1 + local_c).to(tl.float32)
        bb = tl.load(b1 + local_c).to(tl.float32)
    else:
        in_ptr = x2_ptr
        in_channel_stride = f2 * hw
        local_c = c - f1
        w = tl.load(w2 + local_c).to(tl.float32)
        bb = tl.load(b2 + local_c).to(tl.float32)
    total = batch_size * hw
    offs = tl.arange(0, N)
    s = tl.zeros((N,), dtype=tl.float32)
    ss = tl.zeros((N,), dtype=tl.float32)
    for b in range(0, batch_size):
        base = b * in_channel_stride + local_c * hw
        for start in range(0, hw, N):
            idx = start + offs
            mask = idx < hw
            x = tl.load(in_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
            s += x
            ss += x * x
    sum_val = tl.sum(s)
    sumsq = tl.sum(ss)
    mean = sum_val / total
    var = sumsq / total - mean * mean
    inv_std = 1.0 / tl.sqrt(var + eps)
    for bi in range(0, batch_size):
        in_base = bi * in_channel_stride + local_c * hw
        out_base = bi * out_channel_stride + c * hw
        for start in range(0, hw, N):
            idx = start + offs
            mask = idx < hw
            x = tl.load(in_ptr + in_base + idx, mask=mask, other=0.0).to(tl.float32)
            y = (x - mean) * inv_std * w + bb
            tl.store(out_ptr + out_base + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        B = x1.shape[0]
        H = x1.shape[2]
        W = x1.shape[3]
        hw = H * W
        f1 = self.num_features1
        f2 = self.num_features2
        out = torch.empty((B, f1 + f2, H, W), device=x1.device, dtype=x1.dtype)
        N = 1024
        eps = 1e-5
        _bn_cat_forward_kernel[(f1 + f2,)](
            x1, x2, out,
            self.bn1.weight, self.bn1.bias,
            self.bn2.weight, self.bn2.bias,
            B, f1, f2, hw, eps,
            N=N,
        )
        return out
