import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_forward_kernel(
    x_ptr,
    out_ptr,
    weight,
    bias,
    batch_size,
    hw,
    out_channel_stride,
    eps,
    N: tl.constexpr,
):
    # Each program handles one channel: compute mean/var over batch*hw, then normalize
    c = tl.program_id(0)
    base = c * hw
    # accumulate sum and sumsq over all batch*hw elements
    total = batch_size * hw
    offs = tl.arange(0, N)
    s = tl.zeros((N,), dtype=tl.float32)
    ss = tl.zeros((N,), dtype=tl.float32)
    for start in range(0, total, N):
        idx = start + offs
        mask = idx < total
        x = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        s += x
        ss += x * x
    sum_val = tl.sum(s)
    sumsq = tl.sum(ss)
    mean = sum_val / total
    var = sumsq / total - mean * mean
    inv_std = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight + c).to(tl.float32)
    b = tl.load(bias + c).to(tl.float32)
    for start in range(0, total, N):
        idx = start + offs
        mask = idx < total
        x = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * inv_std * w + b
        tl.store(out_ptr + c * out_channel_stride + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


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
        out = torch.empty(
            (B, f1 + f2, H, W), device=x1.device, dtype=x1.dtype
        )
        N = 1024
        eps = 1e-5
        # output channel stride in elements: for a given channel, moving to next
        # batch-spatial index is +1; channel c base is c*hw. out_channel_stride = hw
        _bn_forward_kernel[(f1,)](
            x1, out,
            self.bn1.weight, self.bn1.bias,
            B, hw, hw, eps,
            N=N,
        )
        out2 = out[:, f1:]
        _bn_forward_kernel[(f2,)](
            x2, out2,
            self.bn2.weight, self.bn2.bias,
            B, hw, hw, eps,
            N=N,
        )
        return out
