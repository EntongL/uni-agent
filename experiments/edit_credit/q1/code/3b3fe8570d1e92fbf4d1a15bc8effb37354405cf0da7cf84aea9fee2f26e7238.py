import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_prod_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    M, N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X_ptr + row * N + offs, mask=mask, other=0.0)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0)
    b = tl.load(B_ptr + offs, mask=mask, other=0.0)

    mean = tl.sum(x, axis=0) / N
    xh = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xh * xh, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xh * rstd * w + b
    p = tl.prod(y, axis=0)
    tl.store(Y_ptr + row, p)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        eps = self.eps
        y = torch.empty((M, 1), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = triton.next_power_of_2(N)
        _layernorm_prod_kernel[(M,)](
            x, self.weight, self.bias, y,
            M, N, eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
