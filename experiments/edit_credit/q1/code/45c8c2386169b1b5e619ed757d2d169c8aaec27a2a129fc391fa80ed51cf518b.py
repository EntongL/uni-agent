import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_relu_sum_kernel(
    x_ptr,
    out_ptr,
    total,
    N,
    C,
    BLOCK: tl.constexpr,
):
    # Pass 1: each program accumulates a partial sum of
    #   sum_c (x - relu(x)) * ln(x) + relu(x)
    # over a strided set of elements (fixed grid, loop tiles).
    # NOTE: F.kl_div uses the natural log. tl.log is base-10, so use
    # tl.log2 * ln(2) for the natural logarithm.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    LOG2E = 1.4426950408889634  # 1 / ln(2)

    acc = 0.0
    for start in range(pid * BLOCK, total, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        r = tl.maximum(x, 0.0)
        ln_x = tl.log2(x) * LOG2E
        term = (x - r) * ln_x + r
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
    # Pass 2: reduce partials -> mean (scalar), add bias, store shape (C,).
    offs = tl.arange(0, BLOCK)
    mask = offs < C
    acc = 0.0
    for s in range(0, nprog):
        v = tl.load(partial_ptr + s)
        acc += v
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
            x, partial, n, n, C, BLOCK=BLOCK,
        )

        out = torch.empty((C,), device=x.device, dtype=x.dtype)
        _finalize_kernel[(1,)](
            partial, self.bias, out, NPROG, n, C, BLOCK=BLOCK,
        )
        return out
