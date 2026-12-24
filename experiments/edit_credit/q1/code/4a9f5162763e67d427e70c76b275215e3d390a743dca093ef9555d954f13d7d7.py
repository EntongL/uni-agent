import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_kernel(X, OUT, WEIGHT, BIAS, N, C, HW, out_n_stride, out_base, eps):
    # Grid: (C,). Each program handles one channel c.
    # X layout: [N, C, HW] contiguous. Element (n, c, hw) at n*C*HW + c*HW + hw.
    # OUT element (n, c, hw) at out_base + n*out_n_stride + c*HW + hw.
    c = tl.program_id(0)
    total = N * HW
    acc_sum = tl.zeros([1], dtype=tl.float32)
    acc_sq = tl.zeros([1], dtype=tl.float32)
    for start in range(0, total, 4096):
        offs = start + tl.arange(0, 4096)
        mask = offs < total
        n = offs // HW
        hw = offs % HW
        x_idx = n * C * HW + c * HW + hw
        v = tl.load(X + x_idx, mask=mask, other=0.0).to(tl.float32)
        acc_sum += tl.sum(v)
        acc_sq += tl.sum(v * v)
    mean = tl.sum(acc_sum) / total
    var = tl.sum(acc_sq) / total - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(WEIGHT + c).to(tl.float32)
    b = tl.load(BIAS + c).to(tl.float32)
    for start in range(0, total, 4096):
        offs = start + tl.arange(0, 4096)
        mask = offs < total
        n = offs // HW
        hw = offs % HW
        x_idx = n * C * HW + c * HW + hw
        v = tl.load(X + x_idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
        out_idx = out_base + n * out_n_stride + c * HW + hw
        tl.store(OUT + out_idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        self.weight1 = torch.ones(num_features1)
        self.bias1 = torch.zeros(num_features1)
        self.weight2 = torch.ones(num_features2)
        self.bias2 = torch.zeros(num_features2)

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        total_c = C1 + C2
        out = torch.empty((N, total_c, H, W), dtype=x1.dtype, device=x1.device)

        w1 = self.weight1.to(device=x1.device, dtype=torch.float32)
        b1 = self.bias1.to(device=x1.device, dtype=torch.float32)
        w2 = self.weight2.to(device=x1.device, dtype=torch.float32)
        b2 = self.bias2.to(device=x1.device, dtype=torch.float32)

        x1f = x1.contiguous()
        x2f = x2.contiguous()

        out_n_stride = total_c * HW

        # out1: base=0, channels 0..C1-1
        _batchnorm_kernel[(C1,)](x1f, out, w1, b1, N, C1, HW, out_n_stride, 0, self.eps)
        # out2: base=C1*HW, channels C1..C1+C2-1 (local c is 0..C2-1)
        _batchnorm_kernel[(C2,)](x2f, out, w2, b2, N, C2, HW, out_n_stride, C1 * HW, self.eps)
        return out
