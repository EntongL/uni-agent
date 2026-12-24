import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    stride_row, n_rows, n_cols, eps,
    HAS_AFFINE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    # flip along batch dimension: source row = (n_rows - 1 - row)
    src_row = n_rows - 1 - row
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + src_row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / n_cols
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd
    if HAS_AFFINE:
        w = tl.load(weight_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = y * w + b
    tl.store(out_ptr + row * stride_row + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalize_shape, eps, elementwise_affine):
        super().__init__()
        self.normalize_shape = normalize_shape
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.weight = nn.Parameter(torch.ones(normalize_shape))
        self.bias = nn.Parameter(torch.zeros(normalize_shape))

    def forward(self, x):
        n_rows, n_cols = x.shape[0], x.shape[1]
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(n_cols)
        grid = (n_rows,)
        _layer_norm_kernel[grid](
            x, self.weight, self.bias, out,
            x.stride(0), n_rows, n_cols, self.eps,
            HAS_AFFINE=self.elementwise_affine,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
