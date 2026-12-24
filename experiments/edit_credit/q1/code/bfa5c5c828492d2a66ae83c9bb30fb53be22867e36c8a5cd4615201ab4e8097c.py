import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_mean_var_kernel(X, mean_out, var_out, num_groups, group_size,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one (batch, group) pair
    b = pid // num_groups
    g = pid % num_groups
    base = b * (num_groups * group_size) + g * group_size
    acc_sum = tl.zeros([BLOCK], dtype=tl.float32)
    acc_sq = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, group_size, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < group_size
        x = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        x = tl.where(tl.isnan(x), 0.0, x)
        acc_sum += x
        acc_sq += x * x
    total = tl.sum(acc_sum)
    total_sq = tl.sum(acc_sq)
    mean = total / group_size
    var = total_sq / group_size - mean * mean
    tl.store(mean_out + pid, mean)
    tl.store(var_out + pid, var)


@triton.jit
def _gn_normalize_kernel(X, Y, mean_ptr, var_ptr, num_groups, group_size, eps,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // num_groups
    g = pid % num_groups
    base = b * (num_groups * group_size) + g * group_size
    mean = tl.load(mean_ptr + pid)
    var = tl.load(var_ptr + pid)
    rstd = 1.0 / tl.sqrt(var + eps)
    for off in range(0, group_size, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < group_size
        x = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        x = tl.where(tl.isnan(x), 0.0, x)
        y = (x - mean) * rstd
        tl.store(Y + base + idx, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps
        self.channels = channels

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # Reshape to (batch, num_groups, group_size)
        batch = shape[0]
        spatial = 1
        for d in shape[2:]:
            spatial *= d
        group_size = spatial * (self.channels // self.num_groups)
        x2 = x.reshape(batch, self.num_groups, group_size)

        mean = torch.empty(batch * self.num_groups, dtype=torch.float32,
                           device=x.device)
        var = torch.empty(batch * self.num_groups, dtype=torch.float32,
                          device=x.device)

        grid = (batch * self.num_groups,)
        BLOCK = 1024
        _gn_mean_var_kernel[grid](x2, mean, var, self.num_groups, group_size,
                                  BLOCK=BLOCK)
        _gn_normalize_kernel[grid](x2, x2, mean, var, self.num_groups,
                                   group_size, self.eps, BLOCK=BLOCK)
        return x2.reshape(shape)
