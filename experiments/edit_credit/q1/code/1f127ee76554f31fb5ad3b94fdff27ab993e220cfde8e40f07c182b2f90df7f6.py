import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_kernel(X, OUT, WEIGHT, BIAS, N, HW, eps):
    # Grid: (C,). Each program handles one channel.
    # BatchNorm2d: normalize over (N, H, W) for each channel.
    c = tl.program_id(0)
    total = N * HW
    acc_sum = tl.zeros([1], dtype=tl.float32)
    acc_sq = tl.zeros([1], dtype=tl.float32)
    for start in range(0, total, 4096):
        offs = start + tl.arange(0, 4096)
        mask = offs < total
        ptr = X + c * HW + offs
        v = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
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
        ptr = X + c * HW + offs
        v = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
        tl.store(OUT + c * HW + offs, y, mask=mask)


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
        out = torch.empty((N, C1 + C2, H, W), dtype=x1.dtype, device=x1.device)
        out1 = out[:, :C1]
        out2 = out[:, C1:]

        w1 = self.weight1.to(device=x1.device, dtype=torch.float32)
        b1 = self.bias1.to(device=x1.device, dtype=torch.float32)
        w2 = self.weight2.to(device=x1.device, dtype=torch.float32)
        b2 = self.bias2.to(device=x1.device, dtype=torch.float32)

        x1f = x1.contiguous()
        x2f = x2.contiguous()

        _batchnorm_kernel[(C1,)](x1f, out1, w1, b1, N, HW, self.eps)
        _batchnorm_kernel[(C2,)](x2f, out2, w2, b2, N, HW, self.eps)
        return out
