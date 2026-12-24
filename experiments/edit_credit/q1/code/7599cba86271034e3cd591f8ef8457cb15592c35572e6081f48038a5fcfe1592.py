import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_layernorm_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    N,
    eps,
    HAS_AFFINE,
    BLOCK: tl.constexpr,
):
    # One program handles one output row. The flip along dim 0 means the
    # source row for output row `row` is (N_rows - 1 - row); we read it
    # directly via the pointer arithmetic below.
    row = tl.program_id(0)
    src_row = tl.num_programs(0) - 1 - row

    # First pass: compute mean and variance over the row.
    mean = 0.0
    m2 = 0.0
    for start in range(0, N, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(x_ptr + src_row * N + cols, mask=mask, other=0.0)
        xf = x.to(tl.float32)
        xf = tl.where(mask, xf, 0.0)
        mean += tl.sum(xf, axis=0)
        m2 += tl.sum(xf * xf, axis=0)
    mean = mean / N
    var = m2 / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # Second pass: normalize and write.
    for start in range(0, N, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(x_ptr + src_row * N + cols, mask=mask, other=0.0)
        xf = x.to(tl.float32)
        y = (xf - mean) * rstd
        if HAS_AFFINE:
            w = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y * w + b
        y = y.to(x_ptr.dtype.element_ty)
        tl.store(out_ptr + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalize_shape, eps, elementwise_affine):
        super().__init__()
        n = normalize_shape[0]
        self.n = n
        self.eps = eps
        self.affine = bool(elementwise_affine)
        if self.affine:
            self.weight = nn.Parameter(torch.ones(n))
            self.bias = nn.Parameter(torch.zeros(n))
        else:
            self.weight = None
            self.bias = None

    def forward(self, x):
        B, N = x.shape
        out = torch.empty_like(x)
        block = min(triton.next_power_of_2(N), 1024)
        if self.affine:
            w = self.weight
            b = self.bias
        else:
            w = x
            b = x
        grid = (B,)
        _flip_layernorm_kernel[grid](
            x,
            w,
            b,
            out,
            N,
            self.eps,
            self.affine,
            BLOCK=block,
            num_warps=8,
        )
        return out
