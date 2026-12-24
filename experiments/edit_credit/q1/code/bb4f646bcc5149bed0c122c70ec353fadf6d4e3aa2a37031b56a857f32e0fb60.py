import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_relu_sum_kernel(
    x_ptr,
    out_ptr,
    total,
    BLOCK: tl.constexpr,
):
    # Per-element KL term matching torch F.kl_div(x, relu(x), log_target=False):
    #   term = target - input * ln(target)   with target = relu(x)
    # Guard x > 0 so that ln(0)/ln(negative) never produces NaN, mirroring the
    # framework's torch.where(input > 0, ...) behaviour.
    # NOTE: tl.log is base-10, so the natural log is tl.log2 * ln(2).
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    LN2 = 0.6931471805599453

    acc = 0.0
    for start in range(pid * BLOCK, total, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        r = tl.maximum(x, 0.0)
        ln_r = tl.log2(r) * LN2
        # where(x > 0, r - x * ln_r, 0)  ->  NaN-free and matches the reference
        term = tl.where(x > 0.0, r - x * ln_r, 0.0)
        acc += tl.sum(tl.where(mask, term, 0.0))

    tl.store(out_ptr + pid, acc)


@triton.jit
def _finalize_kernel(
    partial_ptr,
    bias_ptr,
    out_ptr,
    nprog,
    n,
    C,
    BLOCK: tl.constexpr,
):
    # Reduce partials -> mean over all n elements, add bias, store shape (C,).
    offs = tl.arange(0, BLOCK)
    mask = offs < C
    acc = 0.0
    for s in range(0, nprog):
        acc += tl.load(partial_ptr + s)
    mean = acc / n
    bias = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, mean + bias, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, reduction_ratio, in_features, bias_shape):
        super().__init__()
        self.reduction_ratio = reduction_ratio
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        C = self.in_features
        n = x.numel()
        BLOCK = triton.next_power_of_2(max(C, 1))
        NPROG = 256

        partial = torch.empty(NPROG, device=x.device, dtype=x.dtype)
        _kl_relu_sum_kernel[(NPROG,)](
            x, partial, n, BLOCK=BLOCK,
        )

        out = torch.empty((C,), device=x.device, dtype=x.dtype)
        _finalize_kernel[(1,)](
            partial, self.bias, out, NPROG, n, C, BLOCK=BLOCK,
        )
        return out
