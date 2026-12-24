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
    eps,
    has_affine,
    BLOCK: tl.constexpr,
):
    # Each program normalizes one output row. Output row r is the flipped
    # input row (n - 1 - r), so the flip and LayerNorm are fused into one
    # elementwise/row-reduction pass with no intermediate tensor.
    row = tl.program_id(0)
    src_row = (n - 1) - row
    cols = tl.arange(0, BLOCK)
    mask = cols < n
    x = tl.load(x_ptr + src_row * n + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / n
    xhat = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xhat * xhat, axis=0) / n
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xhat * rstd
    if has_affine:
        w = tl.load(weight_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = y * w + b
    tl.store(out_ptr + row * n + cols, y.to(x_ptr.dtype.element_ty), mask=mask)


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
        out = torch.empty_like(x)
        n = self.n
        BLOCK = triton.next_power_of_2(n)
        grid = (x.shape[0],)
        _flip_layernorm_kernel[grid](
            x,
            self.weight,
            self.bias,
            out,
            n,
            self.eps,
            self.elementwise_affine,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
