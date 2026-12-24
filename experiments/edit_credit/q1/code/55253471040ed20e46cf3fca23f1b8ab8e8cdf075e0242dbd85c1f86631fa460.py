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
    #   sum_c (x - relu(x)) * log(x) + relu(x)
    # over a strided set of elements (fixed grid, loop tiles).
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    acc = 0.0
    for start in range(pid * BLOCK, total, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        r = tl.maximum(x, 0.0)
        term = (x - r) * tl.log(x) + r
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
    # Pass 2: reduce partials -> mean, add bias, store.
    offs = tl.arange(0, BLOCK)
    mask = offs < C
    acc = 0.0
    for s in range(0, nprog):
        v = tl.load(partial_ptr + s, mask=offs < nprog, other=0.0)
        acc += tl.sum(v)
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
        shape = x.shape
        C = self.in_features
        n = x.numel()
        BLOCK = triton.next_power_of_2(max(C, 1))
        NPROG = 256

        partial = torch.empty(NPROG, device=x.device, dtype=x.dtype)
        _kl_relu_sum_kernel[(NPROG,)](
            x, partial, n, n, C, BLOCK=BLOCK,
        )

        out = torch.empty(shape, device=x.device, dtype=x.dtype)
        _finalize_kernel[(1,)](
            partial, self.bias, out, NPROG, n, C, BLOCK=BLOCK,
        )
        return out
