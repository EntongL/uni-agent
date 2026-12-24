import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_layernorm_kernel(
    X,
    W,
    BIAS,
    Y,
    B,
    N,
    eps,
    HAS_AFFINE,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    # Flip along the batch (row) dimension: output row r is produced from
    # input row (B - 1 - r).
    src_row = B - 1 - row

    cols = tl.arange(0, BLOCK)
    mask = cols < N

    x = tl.load(X + src_row * N + cols, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd
    if HAS_AFFINE:
        w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(BIAS + cols, mask=mask, other=0.0).to(tl.float32)
        y = y * w + b

    tl.store(Y + row * N + cols, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalize_shape, eps, elementwise_affine):
        super().__init__()
        self.normalize_shape = normalize_shape
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        n = normalize_shape[0]
        self.register_buffer("weight", torch.ones(n, dtype=torch.float32))
        self.register_buffer("bias", torch.zeros(n, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        B, N = x.shape
        BLOCK = triton.next_power_of_2(N)
        grid = (B,)
        _flip_layernorm_kernel[grid](
            x,
            self.weight,
            self.bias,
            out,
            B,
            N,
            self.eps,
            self.elementwise_affine,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
