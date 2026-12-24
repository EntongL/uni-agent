import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_train_mean_var_kernel(
    x_ptr, mean_ptr, var_ptr,
    N, C, HW,
    BLOCK: tl.constexpr,
):
    # Compute per-channel mean and var over N*HW elements (train mode BatchNorm2d)
    c = tl.program_id(0)
    _sum = 0.0
    _sum_sq = 0.0
    for n in range(0, N):
        base_idx = (n * C + c) * HW
        for h_base in range(0, HW, BLOCK):
            h_offs = h_base + tl.arange(0, BLOCK)
            mask = h_offs < HW
            vals = tl.load(x_ptr + base_idx + h_offs, mask=mask, other=0.0)
            _sum += tl.sum(vals)
            _sum_sq += tl.sum(vals * vals)
    count = tl.cast(N * HW, tl.float32)
    mean = _sum / count
    var = _sum_sq / count - mean * mean
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)


@triton.jit
def _bn2d_train_apply_kernel(
    x_ptr, other_ptr, out_ptr, mean_ptr, var_ptr, weight_ptr, bias_ptr,
    N, C, HW, eps,
    BLOCK: tl.constexpr,
):
    # Apply batchnorm (train mode) and xor with other, write to out
    pid = tl.program_id(0)
    total = N * C * HW
    num_programs = tl.num_programs(0)
    for base in range(pid * BLOCK, total, num_programs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        # flat index -> channel: c = (offs // HW) % C
        c = (offs // HW) % C
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        m = tl.load(mean_ptr + c, mask=mask, other=0.0)
        v = tl.load(var_ptr + c, mask=mask, other=1.0)
        w = tl.load(weight_ptr + c, mask=mask, other=1.0)
        b = tl.load(bias_ptr + c, mask=mask, other=0.0)
        normed = (x - m) / tl.sqrt(v + eps) * w + b
        other_val = tl.load(other_ptr + offs, mask=mask, other=0)
        result = ((normed.to(tl.int32) ^ other_val.to(tl.int32))).to(tl.float32)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        eps = self.batch_norm.eps

        # Allocate temp buffers for mean/var
        mean_buf = torch.empty(C, device=x.device, dtype=torch.float32)
        var_buf = torch.empty(C, device=x.device, dtype=torch.float32)
        out = torch.empty_like(x)

        # Kernel 1: compute per-channel mean and var (train mode)
        _bn2d_train_mean_var_kernel[(C,)](
            x, mean_buf, var_buf,
            N, C, HW,
            BLOCK=1024,
            num_warps=4,
        )

        # Kernel 2: apply batchnorm and xor, write to out
        BLOCK = 1024
        grid = (256,)
        _bn2d_train_apply_kernel[grid](
            x, self.other, out, mean_buf, var_buf,
            self.batch_norm.weight, self.batch_norm.bias,
            N, C, HW, eps,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
