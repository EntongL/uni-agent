import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_kernel(
    X,              # pointer to input (R, N) row-major
    W,              # pointer to weight (N,)
    B,              # pointer to bias (N,)
    Y,              # pointer to output (R, N) row-major
    R,              # number of rows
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

    y = (xc * rstd) * w + b

    obase = Y + row * N
    tl.store(obase + offs, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape)
        self.identity = nn.Identity()
        self._eps = self.layer_norm.eps
        # normalized_shape may be int or tuple; here it is the last-dim length
        if isinstance(normalized_shape, (tuple, list)):
            self._N = int(normalized_shape[-1])
        else:
            self._N = int(normalized_shape)

    def forward(self, x):
        x = x.contiguous()
        N = self._N
        inner = x.reshape(-1, N)
        R = inner.shape[0]
        y = torch.empty_like(inner)

        BLOCK_N = triton.next_power_of_2(N)
        _layernorm_kernel[(R,)](
            inner,
            self.layer_norm.weight,
            self.layer_norm.bias,
            y,
            R,
            N,
            self._eps,
            BLOCK_N=BLOCK_N,
        )
        y = y.reshape(x.shape)
        return y
