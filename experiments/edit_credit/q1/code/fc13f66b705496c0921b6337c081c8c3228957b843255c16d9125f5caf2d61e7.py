import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_any_kernel(X, W, B, RES,
                   M, N,
                   eps,
                   BLOCK_SIZE: tl.constexpr):
    """Fused LayerNorm + any(nonzero) reduction.
    Each program handles one row of X (shape [M, N]).
    Computes LN(row), checks if any element is nonzero, atomically ORs into RES.
    """
    row_idx = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x_ptr = X + row_idx * N + offs
    x = tl.load(x_ptr, mask=mask, other=0.0)

    mean = tl.sum(x, axis=0) / N
    x_centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x_centered * x_centered, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)

    y = x_centered * rstd * w + b
    # Check if any element in this row is non-zero
    row_any = tl.sum(tl.where(y != 0, 1, 0), axis=0)
    flag = tl.where(row_any > 0, 1, 0)
    tl.atomic_max(RES, flag)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps, elementwise_affine=True):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        n = normalized_shape
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(n))
            self.bias = nn.Parameter(torch.zeros(n))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x):
        N = self.normalized_shape
        M = x.numel() // N
        x_2d = x.reshape(M, N)

        RES = torch.zeros(1, dtype=torch.int32, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _ln_any_kernel[(M,)](x_2d, self.weight, self.bias, RES, M, N, self.eps, BLOCK_SIZE=BLOCK_SIZE)

        result = RES.to(torch.bool).reshape(())
        return result
