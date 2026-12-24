import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(
    x_ptr, other_ptr, running_mean_ptr, running_var_ptr, weight_ptr, bias_ptr,
    out_ptr, N, C, HW, eps,
    BLOCK_HW: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_n = tl.program_id(1)
    # channel within this program batch
    base = (pid_n * C + pid_c) * HW
    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW
    x = tl.load(x_ptr + base + offs, mask=mask)
    mean = tl.load(running_mean_ptr + pid_c)
    var = tl.load(running_var_ptr + pid_c)
    w = tl.load(weight_ptr + pid_c)
    b = tl.load(bias_ptr + pid_c)
    inv_std = 1.0 / tl.sqrt(var + eps)
    y = (x - mean) * inv_std * w + b
    y_int = tl.floor(y + 0.5).to(tl.int32)
    o_int = tl.load(other_ptr + base + offs, mask=mask).to(tl.int32)
    result = tl.bitwise_xor(y_int, o_int).to(tl.float32)
    tl.store(out_ptr + base + offs, result, mask=mask)


@triton.jit
def _bn_xor_loop_kernel(
    x_ptr, other_ptr, running_mean_ptr, running_var_ptr, weight_ptr, bias_ptr,
    out_ptr, N, C, HW, eps,
    BLOCK_HW: tl.constexpr,
):
    total = N * C
    nprog = tl.num_programs(0)
    idx = tl.program_id(0)
    # iterate over (n, c) pairs
    for i in range(idx, total, nprog):
        pid_n = i // C
        pid_c = i % C
        base = i * HW
        offs = tl.arange(0, BLOCK_HW)
        mask = offs < HW
        x = tl.load(x_ptr + base + offs, mask=mask)
        mean = tl.load(running_mean_ptr + pid_c)
        var = tl.load(running_var_ptr + pid_c)
        w = tl.load(weight_ptr + pid_c)
        b = tl.load(bias_ptr + pid_c)
        inv_std = 1.0 / tl.sqrt(var + eps)
        y = (x - mean) * inv_std * w + b
        y_int = tl.floor(y + 0.5).to(tl.int32)
        o_int = tl.load(other_ptr + base + offs, mask=mask).to(tl.int32)
        result = tl.bitwise_xor(y_int, o_int).to(tl.float32)
        tl.store(out_ptr + base + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        self.batch_norm.eval()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        HW = H * W
        eps = self.batch_norm.eps
        # grid: (C, N) for the 2D kernel
        grid = (C, N)
        BLOCK_HW = triton.next_power_of_2(HW)
        _bn_xor_kernel[grid](
            x, self.other,
            self.batch_norm.running_mean, self.batch_norm.running_var,
            self.batch_norm.weight, self.batch_norm.bias,
            out, N, C, HW, eps,
            BLOCK_HW=BLOCK_HW,
        )
        return out
