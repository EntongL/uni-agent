import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_cat_kernel(X1, X2, OUT, W1, B1, W2, B2, N, C1, C2, HW, eps):
    # Grid: (C1 + C2,). Programs 0..C1-1 handle x1, programs C1..C1+C2-1 handle x2.
    # BatchNorm2d normalizes over (N, H, W) for each channel.
    # Input layout is [N, C, H, W]: element (n, c, hw) lives at n*C*HW + c*HW + hw.
    c_global = tl.program_id(0)
    if c_global < C1:
        c = c_global
        C = C1
        total = N * HW
        acc_sum = tl.zeros([1], dtype=tl.float32)
        acc_sq = tl.zeros([1], dtype=tl.float32)
        for start in range(0, total, 4096):
            offs = start + tl.arange(0, 4096)
            mask = offs < total
            n = offs // HW
            hw = offs % HW
            x_idx = n * C * HW + c * HW + hw
            v = tl.load(X1 + x_idx, mask=mask, other=0.0).to(tl.float32)
            acc_sum += tl.sum(v)
            acc_sq += tl.sum(v * v)
        mean = tl.sum(acc_sum) / total
        var = tl.sum(acc_sq) / total - mean * mean
        rstd = 1.0 / tl.sqrt(var + eps)
        w = tl.load(W1 + c).to(tl.float32)
        b = tl.load(B1 + c).to(tl.float32)
        for start in range(0, total, 4096):
            offs = start + tl.arange(0, 4096)
            mask = offs < total
            n = offs // HW
            hw = offs % HW
            x_idx = n * C * HW + c * HW + hw
            v = tl.load(X1 + x_idx, mask=mask, other=0.0).to(tl.float32)
            y = (v - mean) * rstd * w + b
            out_idx = n * (C1 + C2) * HW + c * HW + hw
            tl.store(OUT + out_idx, y, mask=mask)
    else:
        c = c_global - C1
        C = C2
        total = N * HW
        acc_sum = tl.zeros([1], dtype=tl.float32)
        acc_sq = tl.zeros([1], dtype=tl.float32)
        for start in range(0, total, 4096):
            offs = start + tl.arange(0, 4096)
            mask = offs < total
            n = offs // HW
            hw = offs % HW
            x_idx = n * C * HW + c * HW + hw
            v = tl.load(X2 + x_idx, mask=mask, other=0.0).to(tl.float32)
            acc_sum += tl.sum(v)
            acc_sq += tl.sum(v * v)
        mean = tl.sum(acc_sum) / total
        var = tl.sum(acc_sq) / total - mean * mean
        rstd = 1.0 / tl.sqrt(var + eps)
        w = tl.load(W2 + c).to(tl.float32)
        b = tl.load(B2 + c).to(tl.float32)
        for start in range(0, total, 4096):
            offs = start + tl.arange(0, 4096)
            mask = offs < total
            n = offs // HW
            hw = offs % HW
            x_idx = n * C * HW + c * HW + hw
            v = tl.load(X2 + x_idx, mask=mask, other=0.0).to(tl.float32)
            y = (v - mean) * rstd * w + b
            out_idx = n * (C1 + C2) * HW + (C1 + c) * HW + hw
            tl.store(OUT + out_idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        self.register_buffer('weight1', torch.ones(num_features1))
        self.register_buffer('bias1', torch.zeros(num_features1))
        self.register_buffer('weight2', torch.ones(num_features2))
        self.register_buffer('bias2', torch.zeros(num_features2))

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

        _batchnorm_cat_kernel[(total_c,)](
            x1f, x2f, out, w1, b1, w2, b2, N, C1, C2, HW, self.eps
        )
        return out
