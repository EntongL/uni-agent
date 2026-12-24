import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_kernel(X, W, B, OUT,
               M, N,  # M = number of rows (batch*seq), N = normalized_shape
               eps,
               BLOCK_SIZE: tl.constexpr):
    """Compute LayerNorm for each row of X (shape [M, N]) with weight W and bias B (shape [N])."""
    row_idx = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x_ptr = X + row_idx * N + offs
    x = tl.load(x_ptr, mask=mask)

    mean = tl.sum(x, axis=0) / N
    x_centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x_centered * x_centered, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + offs, mask=mask)
    b = tl.load(B + offs, mask=mask)

    y = x_centered * rstd * w + b
    out_ptr = OUT + row_idx * N + offs
    tl.store(out_ptr, y, mask=mask)


@triton.jit
def _any_kernel(OUT, RES,
                total_elements,
               BLOCK_SIZE: tl.constexpr):
    """Reduce OUT with logical-OR of (element != 0), store bool result to RES."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements
    vals = tl.load(OUT + offs, mask=mask, other=0.0)
    # any non-zero
    local_any = tl.sum(tl.where(vals != 0, 1, 0), axis=0)
    # atomic add to a counter, or just store partial and reduce
    # Use atomic max with 1 if any non-zero in this block
    flag = tl.where(local_any > 0, 1, 0)
    tl.atomic_max(RES, flag)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps, elementwise_affine=True):
        super().__init__()
        self.normalized_shape = normalized_shape if isinstance(normalized_shape, int) else tuple(normalized_shape)
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        n = self.normalized_shape[-1] if isinstance(self.normalized_shape, tuple) else self.normalized_shape
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(n))
            self.bias = nn.Parameter(torch.zeros(n))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x):
        orig_shape = x.shape
        ndim_norm = len(self.normalized_shape) if isinstance(self.normalized_shape, tuple) else 1
        # Reshape to (-1, N) where N = normalized_shape product
        N = 1
        for s in (self.normalized_shape if isinstance(self.normalized_shape, tuple) else (self.normalized_shape,)):
            N *= s
        M = x.numel() // N
        x_2d = x.reshape(M, N)

        OUT = torch.empty_like(x_2d)
        eps = self.eps

        BLOCK_SIZE = triton.next_power_of_2(N)
        _ln_kernel[(M,)](x_2d, self.weight, self.bias, OUT, M, N, eps, BLOCK_SIZE=BLOCK_SIZE)

        # Now compute torch.any(OUT)
        total = OUT.numel()
        RES = torch.zeros(1, dtype=torch.int32, device=x.device)
        ANY_BLOCK = 1024
        any_grid = (triton.cdiv(total, ANY_BLOCK),)
        _any_kernel[any_grid](OUT, RES, total, BLOCK_SIZE=ANY_BLOCK)

        # Convert int flag to bool scalar tensor matching torch.any return type
        result = (RES[0] != 0).to(torch.bool).reshape(())
        return result
