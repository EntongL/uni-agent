import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce_kernel(
    X, sum_ptr, sqsum_ptr,
    N, C, HW,
    BLOCK: tl.constexpr,
):
    # grid: (C,) - each program handles one channel
    c = tl.program_id(0)
    total = tl.zeros((), dtype=tl.float32)
    sq_total = tl.zeros((), dtype=tl.float32)
    for n in range(0, N):
        base = n * C * HW + c * HW
        for off in range(0, HW, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < HW
            v = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
            total += tl.sum(v)
            sq_total += tl.sum(v * v)
    tl.store(sum_ptr + c, total)
    tl.store(sqsum_ptr + c, sq_total)


@triton.jit
def _bn_xor_apply_kernel(
    X, Other, Out, sum_ptr, sqsum_ptr, weight, bias,
    C, HW, N, total_elems, eps,
    BLOCK: tl.constexpr,
):
    # Training mode batchnorm:
    # mean = sum / (N * HW)
    # var_biased = sqsum / (N * HW) - mean^2
    # var_unbiased = var_biased * (N * HW) / (N * HW - 1)
    # inv_std = 1 / sqrt(var_unbiased + eps)
    # result = (x - mean) * inv_std * w + b
    # out = (int(result) ^ int(other)).float()
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    stride = total_elems // num_progs
    start = pid * stride
    end = start + stride
    if pid == num_progs - 1:
        end = total_elems
    batch_size_f = N.to(tl.float32) * HW.to(tl.float32)
    batch_size_m1 = (N.to(tl.float32) * HW.to(tl.float32)) - 1.0
    for off in range(start, end, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total_elems
        xv = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        ov = tl.load(Other + idx, mask=mask, other=0.0)
        ch = (idx // HW) % C
        w = tl.load(weight + ch, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(bias + ch, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(sum_ptr + ch, mask=mask, other=0.0).to(tl.float32)
        ss = tl.load(sqsum_ptr + ch, mask=mask, other=0.0).to(tl.float32)
        mean_c = s / batch_size_f
        var_biased = ss / batch_size_f - mean_c * mean_c
        var_unbiased = var_biased * batch_size_f / batch_size_m1
        inv_std = 1.0 / tl.sqrt(var_unbiased + eps)
        yv = (xv - mean_c) * inv_std * w + b
        yi = yv.to(tl.int32)
        oi = ov.to(tl.int32)
        xr = yi ^ oi
        tl.store(Out + idx, xr.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        hw = h * w
        total_elems = x.numel()
        other = self.other.contiguous()
        out = torch.empty_like(x)

        sum_buf = torch.empty(c, dtype=torch.float32, device=x.device)
        sqsum_buf = torch.empty(c, dtype=torch.float32, device=x.device)

        # Pass 1: reduce
        _bn_reduce_kernel[(c,)](
            x, sum_buf, sqsum_buf, n, c, hw,
            BLOCK=4096,
        )

        # Pass 2: apply batchnorm + xor
        BLOCK = 1024
        grid = (256,)
        _bn_xor_apply_kernel[grid](
            x, other, out,
            sum_buf, sqsum_buf,
            self.batch_norm.weight,
            self.batch_norm.bias,
            c, hw, n, total_elems, self.batch_norm.eps,
            BLOCK=BLOCK,
        )
        return out
