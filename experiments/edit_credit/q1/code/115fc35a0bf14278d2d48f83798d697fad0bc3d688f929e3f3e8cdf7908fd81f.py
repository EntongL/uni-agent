import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_layer_norm_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    N,
    eps,
    HAS_AFFINE,
    BLOCK: tl.constexpr,
):
    # One program handles one output row.
    row = tl.program_id(0)
    src_row = N - 1 - row  # flip along batch dimension

    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + src_row * N + cols, mask=mask, other=0.0)
    x = x.to(tl.float32)

    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd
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
        block = triton.next_power_of_2(N)
        if self.affine:
            w = self.weight
            b = self.bias
        else:
            w = x
            b = x
        grid = (B,)
        _flip_layer_norm_kernel[grid](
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
