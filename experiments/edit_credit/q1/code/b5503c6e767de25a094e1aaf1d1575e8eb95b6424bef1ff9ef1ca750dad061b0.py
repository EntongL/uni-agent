import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_mean_kernel(
    x_ptr, mean_ptr, numel, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    acc_sum = tl.zeros((), dtype=tl.float32)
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
    tl.atomic_add(mean_ptr, acc_sum)


@triton.jit
def _bn2d_var_kernel(
    x_ptr, var_ptr, mean_val, numel, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    acc_var = tl.zeros((), dtype=tl.float32)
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
        d = v - mean_val
        acc_var += tl.sum(d * d)
    tl.atomic_add(var_ptr, acc_var)


@triton.jit
def _bn2d_apply_kernel(
    x_ptr, other_ptr, out_ptr, weight_ptr, bias_ptr,
    mean_val, var_val,
    numel, eps, C, HW, BLOCK: tl.constexpr
):
    rstd = 1.0 / tl.sqrt(var_val + eps)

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
        y = (v - mean_val) * rstd * w + b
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

        out = torch.empty_like(x)
        BLOCK = 4096
        NUM_PROGS = 256

        sum_buf = torch.zeros(1, dtype=torch.float32, device=x.device)
        _bn2d_mean_kernel[(NUM_PROGS,)](
            x, sum_buf, numel, BLOCK=BLOCK, num_warps=8
        )
        mean_val = sum_buf.item() / numel

        var_buf = torch.zeros(1, dtype=torch.float32, device=x.device)
        _bn2d_var_kernel[(NUM_PROGS,)](
            x, var_buf, mean_val, numel, BLOCK=BLOCK, num_warps=8
        )
        var_val = var_buf.item() / numel

        _bn2d_apply_kernel[(NUM_PROGS,)](
            x, self.other, out,
            self.batch_norm.weight, self.batch_norm.bias,
            mean_val, var_val,
            numel, self.batch_norm.eps, C, HW,
            BLOCK=BLOCK,
            num_warps=8
        )

        return out
