import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x_ptr, mean_ptr, var_ptr, N, HW,
    BLOCK_NHW: tl.constexpr,
):
    pid_c = tl.program_id(0)
    total = N * HW
    s = tl.zeros((1,), dtype=tl.float32)
    sq = tl.zeros((1,), dtype=tl.float32)
    for off in range(0, total, BLOCK_NHW):
        offs = off + tl.arange(0, BLOCK_NHW)
        mask = offs < total
        idx = offs // HW
        within = offs % HW
        addr = idx * HW + pid_c * HW + within
        vals = tl.load(x_ptr + addr, mask=mask, other=0.0)
        s += tl.sum(vals)
        sq += tl.sum(vals * vals)
    count = total.to(tl.float32)
    mean = s / count
    var = (sq - count * mean * mean) / (count - 1.0)
    tl.store(mean_ptr + pid_c, mean)
    tl.store(var_ptr + pid_c, var)


@triton.jit
def _bn_apply_kernel(
    x_ptr, other_ptr, mean_ptr, var_ptr, weight_ptr, bias_ptr,
    out_ptr, N, C, HW, eps,
    BLOCK_HW: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_n = tl.program_id(1)
    base = (pid_n * C + pid_c) * HW
    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW
    x = tl.load(x_ptr + base + offs, mask=mask)
    mean = tl.load(mean_ptr + pid_c)
    var = tl.load(var_ptr + pid_c)
    w = tl.load(weight_ptr + pid_c)
    b = tl.load(bias_ptr + pid_c)
    inv_std = 1.0 / tl.sqrt(var + eps)
    y = (x - mean) * inv_std * w + b
    y_int = y.to(tl.int32)
    o_int = tl.load(other_ptr + base + offs, mask=mask).to(tl.int32)
    result = (y_int ^ o_int).to(tl.float32)
    tl.store(out_ptr + base + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        HW = H * W
        eps = self.batch_norm.eps

        mean_buf = torch.empty(C, device=x.device, dtype=torch.float32)
        var_buf = torch.empty(C, device=x.device, dtype=torch.float32)
        BLOCK_NHW = 4096
        _bn_stats_kernel[(C,)](
            x, mean_buf, var_buf, N, HW,
            BLOCK_NHW=BLOCK_NHW,
        )

        grid = (C, N)
        BLOCK_HW = triton.next_power_of_2(HW)
        _bn_apply_kernel[grid](
            x, self.other, mean_buf, var_buf,
            self.batch_norm.weight, self.batch_norm.bias,
            out, N, C, HW, eps,
            BLOCK_HW=BLOCK_HW,
        )
        return out
