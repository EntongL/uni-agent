import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_partial_kernel(
    x_ptr, acc_sum_ptr, acc_sq_ptr,
    batch, hw,
    BLOCK_N: tl.constexpr,
):
    total = batch * hw
    f = tl.program_id(0)
    c = tl.program_id(1)
    base = f * total
    start = c * BLOCK_N
    n = tl.minimum(BLOCK_N, total - start)
    offs = start + tl.arange(0, BLOCK_N)
    mask = tl.arange(0, BLOCK_N) < n
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    tl.atomic_add(acc_sum_ptr + f, tl.sum(x))
    tl.atomic_add(acc_sq_ptr + f, tl.sum(x * x))


@triton.jit
def _bn_finalize_kernel(
    acc_sum_ptr, acc_sq_ptr, mean_ptr, rstd_ptr,
    count, eps,
):
    f = tl.program_id(0)
    s = tl.load(acc_sum_ptr + f)
    q = tl.load(acc_sq_ptr + f)
    mean = s / count
    var = q / count - mean * mean
    tl.store(mean_ptr + f, mean)
    tl.store(rstd_ptr + f, tl.math.rsqrt(var + eps))


@triton.jit
def _bn_apply_kernel(
    x_ptr, mean_ptr, rstd_ptr, weight_ptr, bias_ptr, other_ptr, out_ptr,
    batch, num_features, hw,
    BLOCK_HW: tl.constexpr,
):
    n_programs = tl.num_programs(0)
    total_bf = batch * num_features
    for base in range(0, total_bf, n_programs):
        bf = base + tl.program_id(0)
        active = bf < total_bf
        b = tl.minimum(bf // num_features, batch - 1)
        f = tl.minimum(bf % num_features, num_features - 1)

        hw_offs = tl.arange(0, BLOCK_HW)
        hw_mask = hw_offs < hw
        x_off = b * num_features * hw + f * hw + hw_offs

        mean = tl.load(mean_ptr + f)
        rstd = tl.load(rstd_ptr + f)
        w = tl.load(weight_ptr + f).to(tl.float32)
        bval = tl.load(bias_ptr + f).to(tl.float32)

        x = tl.load(x_ptr + x_off, mask=hw_mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd * w + bval

        oi = tl.load(other_ptr + x_off, mask=hw_mask, other=0.0)
        result = tl.inline_asm_elementwise(
            asm="xori $0, $1, $2;",
            constraints="=r,r,r",
            args=[y, oi],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

        tl.store(out_ptr + x_off, result, mask=hw_mask & active)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self.num_features = num_features
        self.other_shape = other_shape

    def forward(self, x):
        x = x.contiguous()
        batch, num_features, height, width = x.shape
        hw = height * width
        total = batch * hw
        out = torch.empty_like(x)

        weight = self.batch_norm.weight
        bias = self.batch_norm.bias
        eps = self.batch_norm.eps

        dev = x.device
        acc_sum = torch.zeros(num_features, device=dev, dtype=torch.float32)
        acc_sq = torch.zeros(num_features, device=dev, dtype=torch.float32)
        mean_buf = torch.empty(num_features, device=dev, dtype=torch.float32)
        rstd_buf = torch.empty(num_features, device=dev, dtype=torch.float32)

        BLOCK_N = 1024
        num_chunks = (total + BLOCK_N - 1) // BLOCK_N
        _bn_partial_kernel[(num_features, num_chunks)](
            x, acc_sum, acc_sq,
            batch, hw,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        _bn_finalize_kernel[(num_features,)](
            acc_sum, acc_sq, mean_buf, rstd_buf,
            total, eps,
        )
        BLOCK_HW = 128
        while BLOCK_HW < hw:
            BLOCK_HW *= 2
        _bn_apply_kernel[(256,)](
            x, mean_buf, rstd_buf, weight, bias, self.other, out,
            batch, num_features, hw,
            BLOCK_HW=BLOCK_HW,
            num_warps=4,
        )
        return out
