import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    N, eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    mean = tl.sum(x) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff) / N
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + cols, mask=mask, other=1.0)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0)
    y = (x - mean) * rstd * w + b
    tl.store(out_ptr + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps=1e-05, elementwise_affine=True):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(normalized_shape))
            self.bias = nn.Parameter(torch.zeros(normalized_shape))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.clone(x)
        out = torch.empty_like(x)
        N = self.normalized_shape
        rows = x.numel() // N
        grid = (rows,)
        if self.elementwise_affine:
            w = self.weight
            b = self.bias
        else:
            w = torch.ones(N, device=x.device, dtype=x.dtype)
            b = torch.zeros(N, device=x.device, dtype=x.dtype)
        _layer_norm_kernel[grid](
            x, out, w, b, N, self.eps,
            BLOCK_N=N,
        )
        return out
