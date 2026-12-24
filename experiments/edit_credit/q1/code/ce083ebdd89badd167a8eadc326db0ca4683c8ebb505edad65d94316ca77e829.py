import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_row_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X_ptr + row * N + offs, mask=mask, other=0.0)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0)
    b = tl.load(B_ptr + offs, mask=mask, other=0.0)

    mean = tl.sum(x, 0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd * w + b
    tl.store(Y_ptr + row * N + offs, y, mask=mask)


@triton.jit
def _row_prod_kernel(
    Y_ptr, OUT_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    y = tl.load(Y_ptr + row * N + offs, mask=mask, other=1.0)
    acc = tl.sum(tl.log(y), 0)
    prod = tl.exp(acc)
    tl.store(OUT_ptr + row, prod)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape)
        self.eps = self.layer_norm.eps
        self.weight = self.layer_norm.weight
        self.bias = self.layer_norm.bias
        self.N = int(torch.as_tensor(normalized_shape).numel()) if isinstance(normalized_shape, (tuple, list)) else int(normalized_shape)

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        y = torch.empty((B, N), device=x.device, dtype=x.dtype)
        out = torch.empty((B, 1), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _layernorm_row_kernel[(B,)](
            x, self.weight, self.bias, y,
            N, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        _row_prod_kernel[(B,)](
            y, out,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
