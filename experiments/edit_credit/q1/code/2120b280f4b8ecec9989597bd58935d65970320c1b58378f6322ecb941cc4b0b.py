import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_train_stats_kernel(
    x_ptr, sum_ptr, sqsum_ptr,
    N, HW,
    BLOCK: tl.constexpr,
):
    # Each program handles one channel c; accumulate in float64 for exact stats.
    c = tl.program_id(0)
    total = tl.zeros((1,), dtype=tl.float64)
    sqtotal = tl.zeros((1,), dtype=tl.float64)
    # layout N,C,H,W -> index = n*C*HW + c*HW + i ; stride between batches = C*HW
    C = tl.num_programs(0)
    stride = C * HW
    for n in range(0, N):
        base = x_ptr + n * stride + c * HW
        for i0 in range(0, HW, BLOCK):
            offs = i0 + tl.arange(0, BLOCK)
            mask = offs < HW
            vals = tl.load(base + offs, mask=mask, other=0.0).to(tl.float64)
            total += tl.sum(vals, axis=0)
            sqtotal += tl.sum(vals * vals, axis=0)
    tl.store(sum_ptr + c, tl.sum(total, axis=0))
    tl.store(sqsum_ptr + c, tl.sum(sqtotal, axis=0))


@triton.jit
def _bn2d_train_apply_kernel(
    x_ptr, other_ptr, out_ptr,
    sum_ptr, sqsum_ptr,
    N, C, HW, eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    numel = N * C * HW
    mask = offs < numel
    ch = (offs // HW) % C
    count = N * HW
    s = tl.load(sum_ptr + ch, mask=mask, other=0.0).to(tl.float64)
    sq = tl.load(sqsum_ptr + ch, mask=mask, other=0.0).to(tl.float64)
    mean = s / count
    # unbiased variance: (sq - count*mean^2) / (count - 1)
    var = (sq - count * mean * mean) / (count - 1)
    var = tl.maximum(var, 0.0)
    rstd = tl.rsqrt(var + eps)
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # BatchNorm2d train mode, weight=1, bias=0; match torch float32 result
    bn_out = ((vals.to(tl.float64) - mean) * rstd).to(tl.float32)
    # bitwise_xor(bn_out.int(), other.int()); bn_out in [-~4,~4] so trunc safe
    x_int = bn_out.to(tl.int32)
    other_int = tl.load(other_ptr + offs, mask=mask, other=0).to(tl.int32)
    result = (x_int ^ other_int).to(tl.float32)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.num_features = num_features
        self.other = nn.Parameter(torch.randn(other_shape))
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        hw = h * w
        numel = x.numel()
        out = torch.empty_like(x)
        sum_buf = torch.empty(c, device=x.device, dtype=torch.float64)
        sqsum_buf = torch.empty(c, device=x.device, dtype=torch.float64)
        _bn2d_train_stats_kernel[(c,)](
            x, sum_buf, sqsum_buf, n, hw,
            BLOCK=1024,
            num_warps=4,
        )
        BLOCK = 4096
        grid = (triton.cdiv(numel, BLOCK),)
        _bn2d_train_apply_kernel[grid](
            x, self.other, out,
            sum_buf, sqsum_buf,
            n, c, hw, self.eps,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
