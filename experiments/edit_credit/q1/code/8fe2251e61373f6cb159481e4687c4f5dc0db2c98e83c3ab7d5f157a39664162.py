import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(
    X_ptr,          # (M, N) input x
    Scale_ptr,      # pointer to scalar scale value (1-element tensor)
    W_ptr,          # weight (N,)
    B_ptr,          # bias (N,)
    OUT_ptr,        # (M, N) output
    N,              # num_features (runtime)
    eps,
    BLOCK_N: tl.constexpr,
    HAS_AFFINE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    base = X_ptr + row * N

    x = tl.load(base + offs, mask=mask, other=0.0)

    # torch.minimum(x, scale): scale is a 1-element tensor
    s = tl.load(Scale_ptr)
    x = tl.minimum(x, s)

    mean = tl.sum(x, axis=0) / N
    diff = x - mean
    var = tl.sum(diff * diff, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    y = diff * rstd
    if HAS_AFFINE:
        w = tl.load(W_ptr + offs, mask=mask, other=0.0)
        b = tl.load(B_ptr + offs, mask=mask, other=0.0)
        y = y * w + b

    out_base = OUT_ptr + row * N
    tl.store(out_base + offs, y, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, elementwise_affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.scale = nn.Parameter(torch.tensor([2.0]))
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        eps = self.eps
        if self.elementwise_affine:
            w = self.weight
            b = self.bias
        else:
            w = torch.ones(N, device=x.device, dtype=x.dtype)
            b = torch.zeros(N, device=x.device, dtype=x.dtype)
        BLOCK_N = _next_pow2(N)
        grid = (M,)
        _layer_norm_kernel[grid](
            x, self.scale, w, b, out, N, eps,
            BLOCK_N=BLOCK_N,
            HAS_AFFINE=self.elementwise_affine,
        )
        return out
