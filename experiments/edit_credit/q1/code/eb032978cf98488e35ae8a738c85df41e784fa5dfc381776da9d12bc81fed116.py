import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_kernel(
    x_ptr,
    out_ptr,
    weight_ptr,
    bias_ptr,
    rmean_ptr,
    rvar_ptr,
    N,
    HW,
    eps,
    training,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    base = c * (N * HW)
    total = N * HW

    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)

    if training:
        offs = tl.arange(0, BLOCK)
        acc_sum = 0.0
        acc_sq = 0.0
        for s in range(0, total, BLOCK):
            mask = (s + offs) < total
            x = tl.load(x_ptr + base + s + offs, mask=mask, other=0.0).to(tl.float32)
            acc_sum += tl.sum(x)
            acc_sq += tl.sum(x * x)
        mean = acc_sum / total
        var = (acc_sq - acc_sum * acc_sum / total) / (total - 1)
    else:
        mean = tl.load(rmean_ptr + c).to(tl.float32)
        var = tl.load(rvar_ptr + c).to(tl.float32)

    inv_std = tl.rsqrt(var + eps)

    offs = tl.arange(0, BLOCK)
    for s in range(0, total, BLOCK):
        mask = (s + offs) < total
        x = tl.load(x_ptr + base + s + offs, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * inv_std * w + b
        tl.store(out_ptr + base + s + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        out = torch.empty((N, C1 + C2, H, W), device=x1.device, dtype=x1.dtype)

        BLOCK = 1024
        train1 = self.bn1.training
        _bn_kernel[(C1,)](
            x1, out[:, :C1], self.bn1.weight, self.bn1.bias,
            self.bn1.running_mean, self.bn1.running_var,
            N, HW, self.eps, train1, BLOCK=BLOCK,
        )
        train2 = self.bn2.training
        _bn_kernel[(C2,)](
            x2, out[:, C1:], self.bn2.weight, self.bn2.bias,
            self.bn2.running_mean, self.bn2.running_var,
            N, HW, self.eps, train2, BLOCK=BLOCK,
        )
        return out
