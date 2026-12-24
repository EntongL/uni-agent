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
    n,
    m,
    eps,
    has_affine,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Single fused kernel: flip the batch (row) dimension and apply LayerNorm
    # over the last dimension. Each program handles ROWS contiguous output
    # rows [p*ROWS, (p+1)*ROWS). Output row r gets the normalized input row
    # (m-1-r), which reverses the row order (the flip).
    pid = tl.program_id(0)
    r0 = pid * ROWS
    rows = r0 + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    mask = cols < n

    # Load this block of input rows in reversed order.
    src_rows = (m - 1) - rows
    offs = src_rows[:, None] * n + cols[None, :]
    x = tl.load(x_ptr + offs, mask=mask[None, :], other=0.0).to(tl.float32)

    # Per-row LayerNorm.
    mean = tl.sum(x, axis=1) / n
    xhat = tl.where(mask[None, :], x - mean[:, None], 0.0)
    var = tl.sum(xhat * xhat, axis=1) / n
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xhat * rstd[:, None]
    if has_affine:
        w = tl.load(weight_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = y * w[None, :] + b[None, :]

    # Store in original output row order (rows).
    ooffs = rows[:, None] * n + cols[None, :]
    tl.store(out_ptr + ooffs, y.to(x_ptr.dtype.element_ty), mask=mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, normalize_shape, eps, elementwise_affine):
        super().__init__()
        shape = normalize_shape if isinstance(normalize_shape, tuple) else (normalize_shape,)
        self.normalize_shape = shape
        self.n = shape[-1]
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.weight = nn.Parameter(torch.ones(self.n))
        self.bias = nn.Parameter(torch.zeros(self.n))

    def forward(self, x):
        batch = x.shape[0]
        n = self.n
        BLOCK = triton.next_power_of_2(n)
        ROWS = 8
        grid = (triton.cdiv(batch, ROWS),)
        out = torch.empty_like(x)
        _flip_layernorm_kernel[grid](
            x,
            self.weight,
            self.bias,
            out,
            n,
            batch,
            self.eps,
            self.elementwise_affine,
            ROWS=ROWS,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
