import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(
    x_ptr,
    mean_ptr,
    rstd_ptr,
    c: tl.constexpr,
    H: tl.constexpr,
    N: tl.constexpr,
    eps: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    base = x_ptr + pid_n * c * H + pid_c * H

    acc_sum = tl.zeros((BLOCK,), dtype=tl.float32)
    acc_sq = tl.zeros((BLOCK,), dtype=tl.float32)

    for off in range(0, H, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < H
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        x = tl.maximum(x, 0.0)
        acc_sum += x
        acc_sq += x * x

    total = tl.sum(acc_sum)
    total_sq = tl.sum(acc_sq)
    count = H.to(tl.float32)

    mean = total / count
    var = total_sq / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    tl.store(mean_ptr + pid_n * c + pid_c, mean)
    tl.store(rstd_ptr + pid_n * c + pid_c, rstd)


@triton.jit
def _gn_apply_kernel(
    x_ptr,
    out_ptr,
    mean_ptr,
    rstd_ptr,
    w_ptr,
    b_ptr,
    c: tl.constexpr,
    H: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    base = x_ptr + pid_n * c * H + pid_c * H
    obase = out_ptr + pid_n * c * H + pid_c * H

    mean = tl.load(mean_ptr + pid_n * c + pid_c)
    rstd = tl.load(rstd_ptr + pid_n * c + pid_c)
    w = tl.load(w_ptr + pid_c).to(tl.float32)
    b = tl.load(b_ptr + pid_c).to(tl.float32)

    for off in range(0, H, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < H
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        x = tl.maximum(x, 0.0)
        y = (x - mean) * rstd * w + b
        tl.store(obase + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_groups, num_channels, eps, affine):
        super().__init__()
        self.in_channels = in_channels
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)

        mean = torch.empty(N * C, device=x.device, dtype=torch.float32)
        rstd = torch.empty(N * C, device=x.device, dtype=torch.float32)

        BLOCK = 1024
        grid_stats = (N, C)
        _gn_stats_kernel[grid_stats](
            x, mean, rstd,
            c=C, H=HW, N=N, eps=self.eps, BLOCK=BLOCK,
            num_warps=8,
        )

        grid_apply = (N, C)
        _gn_apply_kernel[grid_apply](
            x, out, mean, rstd, self.weight, self.bias,
            c=C, H=HW, N=N, BLOCK=BLOCK,
            num_warps=8,
        )

        return out
