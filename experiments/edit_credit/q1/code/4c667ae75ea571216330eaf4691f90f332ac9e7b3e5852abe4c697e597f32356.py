import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_stats_kernel(
    x_ptr, sum_ptr, sqsum_ptr, numel, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    acc_sum = tl.zeros((), dtype=tl.float32)
    acc_sq = tl.zeros((), dtype=tl.float32)
    n = tl.cdiv(numel, BLOCK)
    step = n // num_progs
    if step == 0:
        step = 1
    start = pid * step
    end = start + step
    if pid == num_progs - 1:
        end = n
    for i in range(start, end):
        off = i * BLOCK + tl.arange(0, BLOCK)
        mask = off < numel
        v = tl.load(x_ptr + off, mask=mask, other=0.0)
        acc_sum += tl.sum(v)
        acc_sq += tl.sum(v * v)
    tl.atomic_add(sum_ptr, acc_sum)
    tl.atomic_add(sqsum_ptr, acc_sq)


@triton.jit
def _bn2d_apply_kernel(
    x_ptr, other_ptr, out_ptr, weight_ptr, bias_ptr,
    running_mean_ptr, running_var_ptr, sum_ptr, sqsum_ptr,
    numel, eps, BLOCK: tl.constexpr
):
    # compute mean/var from accumulators
    total_sum = tl.load(sum_ptr)
    total_sq = tl.load(sqsum_ptr)
    mean = total_sum / numel
    var = total_sq / numel - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    n = tl.cdiv(numel, BLOCK)
    step = n // num_progs
    if step == 0:
        step = 1
    start = pid * step
    end = start + step
    if pid == num_progs - 1:
        end = n
    for i in range(start, end):
        off = i * BLOCK + tl.arange(0, BLOCK)
        mask = off < numel
        v = tl.load(x_ptr + off, mask=mask, other=0.0)
        w = tl.load(weight_ptr + (off % tl.cdiv(numel, 1)), mask=mask, other=1.0)
        b = tl.load(bias_ptr + (off % tl.cdiv(numel, 1)), mask=mask, other=0.0)
        y = (v - mean) * rstd * w + b
        yi = y.to(tl.int32)
        o = tl.load(other_ptr + off, mask=mask, other=0)
        oi = o.to(tl.int32)
        result = (yi ^ oi).to(tl.float32)
        tl.store(out_ptr + off, result, mask=mask)


def _flatten_channel_index(offset, num_features):
    # channel index for a flattened offset in NCHW layout
    # total elements = N * C * H * W, channel = (offset // (H*W)) % C
    pass


@triton.jit
def _bn2d_apply_kernel_v2(
    x_ptr, other_ptr, out_ptr, weight_ptr, bias_ptr,
    sum_ptr, sqsum_ptr,
    numel, eps, C, HW, BLOCK: tl.constexpr
):
    total_sum = tl.load(sum_ptr)
    total_sq = tl.load(sqsum_ptr)
    mean = total_sum / numel
    var = total_sq / numel - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    n = tl.cdiv(numel, BLOCK)
    step = n // num_progs
    if step == 0:
        step = 1
    start = pid * step
    end = start + step
    if pid == num_progs - 1:
        end = n
    for i in range(start, end):
        off = i * BLOCK + tl.arange(0, BLOCK)
        mask = off < numel
        v = tl.load(x_ptr + off, mask=mask, other=0.0)
        channel = (off // HW) % C
        w = tl.load(weight_ptr + channel, mask=mask, other=1.0)
        b = tl.load(bias_ptr + channel, mask=mask, other=0.0)
        y = (v - mean) * rstd * w + b
        yi = y.to(tl.int32)
        o = tl.load(other_ptr + off, mask=mask, other=0)
        oi = o.to(tl.int32)
        result = (yi ^ oi).to(tl.float32)
        tl.store(out_ptr + off, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self.num_features = num_features
        self.other_shape = other_shape

    def forward(self, x):
        numel = x.numel()
        C = self.num_features
        HW = x.shape[2] * x.shape[3]

        sum_buf = torch.zeros(2, dtype=torch.float32, device=x.device)
        out = torch.empty_like(x)

        BLOCK = 4096
        NUM_PROGS = 256

        _bn2d_stats_kernel[(NUM_PROGS,)](
            x, sum_buf, sum_buf + 1, numel, BLOCK=BLOCK,
            num_warps=8
        )

        _bn2d_apply_kernel_v2[(NUM_PROGS,)](
            x, self.other, out,
            self.batch_norm.weight, self.batch_norm.bias,
            sum_buf, sum_buf + 1,
            numel, self.batch_norm.eps, C, HW,
            BLOCK=BLOCK,
            num_warps=8
        )

        return out
