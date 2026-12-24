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
    B,
    eps,
    HAS_AFFINE,
    BLOCK: tl.constexpr,
):
    # Each program handles one output row; the batch flip is done inside the
    # kernel by reading input row (B - 1 - row) instead of using torch.flip.
    row = tl.program_id(0)
    src_row = B - 1 - row
    x_base = x_ptr + src_row * N
    out_base = out_ptr + row * N

    mean = tl.zeros((), dtype=tl.float32)
    var = tl.zeros((), dtype=tl.float32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        mean += tl.sum(x)
        var += tl.sum(x * x)

    mean = mean / N
    var = var / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        if HAS_AFFINE:
            w = tl.load(weight_ptr + offs, mask=mask, other=1.0).to(tl.float32)
            b = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = y * w + b
        tl.store(out_base + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalize_shape, eps, elementwise_affine):
        super().__init__()
        self.normalize_shape = normalize_shape
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.N = normalize_shape[0]
        self.weight = nn.Parameter(torch.ones(self.N))
        self.bias = nn.Parameter(torch.zeros(self.N))

    def forward(self, x):
        out = torch.empty_like(x)
        B, N = x.shape
        BLOCK = 1024
        grid = (B,)
        _flip_layernorm_kernel[grid](
            x,
            self.weight,
            self.bias,
            out,
            N,
            B,
            self.eps,
            self.elementwise_affine,
            BLOCK=BLOCK,
        )
        return out
