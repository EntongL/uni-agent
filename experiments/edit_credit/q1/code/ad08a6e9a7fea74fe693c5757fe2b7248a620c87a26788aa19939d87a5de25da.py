import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(
    X,              # pointer to input (rows, N)
    W,              # pointer to weight (N,)
    B,              # pointer to bias (N,)
    Y,              # pointer to output (rows, N)
    rows,
    N,              # normalized length (last dim)
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    base = X + row * N

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + offs, mask=mask, other=0.0).to(tl.float32)

    y = xc * rstd * w + b

    ybase = Y + row * N
    tl.store(ybase + offs, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape)
        self.identity = nn.Identity()
        self._eps = self.layer_norm.eps
        self._N = int(torch.tensor(normalized_shape).prod()) if not isinstance(normalized_shape, int) else int(normalized_shape)

    def forward(self, x):
        weight = self.layer_norm.weight
        bias = self.layer_norm.bias
        eps = self._eps

        x = x.contiguous()
        N = self._N
        # total rows = x.numel() // N
        rows = x.numel() // N
        x2 = x.view(rows, N)

        y = torch.empty_like(x2)

        BLOCK_N = triton.next_power_of_2(N)
        _layer_norm_kernel[(rows,)](
            x2, weight, bias, y,
            rows, N, eps,
            BLOCK_N=BLOCK_N,
        )

        # identity pass-through; reshape back to original layout
        return y.view(x.shape)
