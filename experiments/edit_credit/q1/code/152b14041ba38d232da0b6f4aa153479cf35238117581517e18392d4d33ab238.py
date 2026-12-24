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
    in_channel_stride,
    out_channel_stride,
    hw,
    eps,
    N: tl.constexpr,
):
    # x layout: [batch][C_in][hw]; channel c, batch b at b*in_channel_stride + c*hw
    # out layout: [batch][C_out_total][hw]; channel c, batch b at b*out_channel_stride + c*hw
    c = tl.program_id(0)
    total = batch_size * hw
    offs = tl.arange(0, N)
    s = tl.zeros((N,), dtype=tl.float32)
    ss = tl.zeros((N,), dtype=tl.float32)
    for b in range(0, batch_size):
        base = b * in_channel_stride + c * hw
        for start in range(0, hw, N):
            idx = start + offs
            mask = idx < hw
            x = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
            s += x
            ss += x * x
    sum_val = tl.sum(s)
    sumsq = tl.sum(ss)
    mean = sum_val / total
    var = sumsq / total - mean * mean
    inv_std = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight + c).to(tl.float32)
    bb = tl.load(bias + c).to(tl.float32)
    for bi in range(0, batch_size):
        in_base = bi * in_channel_stride + c * hw
        out_base = bi * out_channel_stride + c * hw
        for start in range(0, hw, N):
            idx = start + offs
            mask = idx < hw
            x = tl.load(x_ptr + in_base + idx, mask=mask, other=0.0).to(tl.float32)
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
        total_channels = f1 + f2
        out = torch.empty((B, total_channels, H, W), device=x1.device, dtype=x1.dtype)
        N = 1024
        eps = 1e-5
        # First BN: input x1 [B,f1,hw], output into out[:, :f1]
        # out channel stride (per batch) = total_channels * hw
        _bn_forward_kernel[(f1,)](
            x1, out,
            self.bn1.weight, self.bn1.bias,
            B, f1 * hw, total_channels * hw, hw, eps,
            N=N,
        )
        # Second BN: input x2 [B,f2,hw], output into out[:, f1:]
        out2 = out[:, f1:]
        _bn_forward_kernel[(f2,)](
            x2, out2,
            self.bn2.weight, self.bn2.bias,
            B, f2 * hw, total_channels * hw, hw, eps,
            N=N,
        )
        return out
