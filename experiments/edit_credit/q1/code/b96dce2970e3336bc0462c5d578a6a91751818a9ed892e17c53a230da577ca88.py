import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x_ptr, mean_ptr, var_ptr,
    batch, num_channels, hw, eps,
    BLOCK_HW: tl.constexpr,
):
    # One program per channel; reduce over all (n, spatial).
    c = tl.program_id(0)
    acc_sum = tl.zeros([BLOCK_HW], dtype=tl.float32)
    acc_sq = tl.zeros([BLOCK_HW], dtype=tl.float32)
    for n in range(0, batch):
        plane = x_ptr + (n * num_channels + c) * hw
        for start in range(0, hw, BLOCK_HW):
            idx = start + tl.arange(0, BLOCK_HW)
            mask = idx < hw
            v = tl.load(plane + idx, mask=mask, other=0.0).to(tl.float32)
            acc_sum += v
            acc_sq += v * v
    total = tl.sum(acc_sum)
    sq = tl.sum(acc_sq)
    numel = batch * hw
    mean = total / numel
    var = sq / numel - mean * mean
    var = tl.maximum(var, 0.0)
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var + eps)


@triton.jit
def _bn_apply_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr, mean_ptr, var_ptr,
    num_channels, hw,
    BLOCK_HW: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    plane = x_ptr + (n * num_channels + c) * hw
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    mean = tl.load(mean_ptr + c)
    var = tl.load(var_ptr + c)
    inv_std = 1.0 / tl.sqrt(var)
    for start in range(0, hw, BLOCK_HW):
        idx = start + tl.arange(0, BLOCK_HW)
        mask = idx < hw
        v = tl.load(plane + idx, mask=mask, other=0.0).to(tl.float32)
        a = (v - mean) * inv_std * w + b
        tl.store(out_ptr + (n * num_channels + c) * hw + idx, a, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.hw = 32 * 32
        self.block_hw = 1024

    def forward(self, x1, x2):
        batch = x1.shape[0]
        out = torch.empty(
            (batch, self.num_features1 + self.num_features2, x1.shape[2], x1.shape[3]),
            device=x1.device, dtype=x1.dtype,
        )
        eps1 = self.bn1.eps
        eps2 = self.bn2.eps

        mean1 = torch.empty(self.num_features1, device=x1.device, dtype=torch.float32)
        var1 = torch.empty(self.num_features1, device=x1.device, dtype=torch.float32)
        _bn_stats_kernel[(self.num_features1,)](
            x1, mean1, var1, batch, self.num_features1, self.hw, eps1,
            BLOCK_HW=self.block_hw,
        )
        _bn_apply_kernel[(batch, self.num_features1)](
            x1, out, self.bn1.weight, self.bn1.bias, mean1, var1,
            self.num_features1, self.hw, BLOCK_HW=self.block_hw,
        )

        mean2 = torch.empty(self.num_features2, device=x1.device, dtype=torch.float32)
        var2 = torch.empty(self.num_features2, device=x1.device, dtype=torch.float32)
        _bn_stats_kernel[(self.num_features2,)](
            x2, mean2, var2, batch, self.num_features2, self.hw, eps2,
            BLOCK_HW=self.block_hw,
        )
        out2 = out[:, self.num_features1:]
        _bn_apply_kernel[(batch, self.num_features2)](
            x2, out2, self.bn2.weight, self.bn2.bias, mean2, var2,
            self.num_features2, self.hw, BLOCK_HW=self.block_hw,
        )
        return out
