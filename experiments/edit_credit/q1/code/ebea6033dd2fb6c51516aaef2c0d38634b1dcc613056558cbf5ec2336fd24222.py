import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_abs_layernorm_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    M,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_N
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    centered = x - mean
    var = tl.sum(centered * centered, axis=0) / N
    inv_std = 1.0 / tl.sqrt(var + eps)
    normed = centered * inv_std
    w = tl.load(weight_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = normed * w + b
    result = tl.abs(y) * tl.abs(y)
    tl.store(out_ptr + row * N + cols, result.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M = x.shape[0]
        N = self.normalized_shape
        BLOCK_N = triton.next_power_of_2(N)
        grid = (M, triton.cdiv(N, BLOCK_N))
        _pow_abs_layernorm_kernel[grid](
            x,
            self.weight,
            self.bias,
            out,
            M,
            N,
            self.eps,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
