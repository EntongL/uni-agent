import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(
    X_ptr,          # (M, N) input x (already min(x, scale) applied by host? no, apply in kernel)
    Scale_ptr,      # pointer to scalar scale value
    W_ptr,          # weight (N,) or None
    B_ptr,          # bias (N,) or None
    OUT_ptr,        # (M, N) output
    N,              # num_features
    eps,
    HAS_AFFINE: tl.constexpr,
):
    row = tl.program_id(0)
    base = X_ptr + row * N

    offs = tl.arange(0, N)
    x = tl.load(base + offs)

    # torch.minimum(x, scale): scale is a 1-element tensor
    s = tl.load(Scale_ptr)
    x = tl.minimum(x, s)

    mean = tl.sum(x, axis=0) / N
    diff = x - mean
    var = tl.sum(diff * diff, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    y = diff * rstd
    if HAS_AFFINE:
        w = tl.load(W_ptr + offs)
        b = tl.load(B_ptr + offs)
        y = y * w + b

    out_base = OUT_ptr + row * N
    tl.store(out_base + offs, y)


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
            # allocate dummy ones/zeros to keep pointer valid; kernel skips use
            w = torch.ones(N, device=x.device, dtype=x.dtype)
            b = torch.zeros(N, device=x.device, dtype=x.dtype)
        grid = (M,)
        _layer_norm_kernel[grid](
            x, self.scale, w, b, out, N, eps,
            HAS_AFFINE=self.elementwise_affine,
        )
        return out
