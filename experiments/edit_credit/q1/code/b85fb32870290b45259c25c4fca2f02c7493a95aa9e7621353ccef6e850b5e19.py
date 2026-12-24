import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_fwd(
    X,          # *f32 input, row-major (B, N)
    W,          # *f32 weight (N,)
    BIAS,       # *f32 bias   (N,)
    Y,          # *f32 output (B, N)
    n_rows,     # i32 total rows
    eps,        # f32
    N: tl.constexpr,   # normalized width (power of 2 here)
):
    row0 = tl.program_id(0)
    cols = tl.arange(0, N)

    base = X + row0.to(tl.int64) * N
    x = tl.load(base + cols)                       # (N,)

    mean = tl.sum(x, axis=0) / N
    xc = x - mean
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + cols)
    b = tl.load(BIAS + cols)
    y = xc * rstd * w + b

    obase = Y + row0.to(tl.int64) * N
    tl.store(obase + cols, y)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        # Keep the reference affine params so weight/bias/eps match exactly.
        self.layer_norm = nn.LayerNorm(normalized_shape)
        self.identity = nn.Identity()
        ns = normalized_shape
        self._N = int(ns[-1]) if isinstance(ns, (tuple, list)) else int(ns)
        self._eps = float(self.layer_norm.eps)

    def forward(self, x):
        N = self._N
        x2 = x.reshape(-1, N)
        n_rows = x2.shape[0]
        y = torch.empty_like(x2)
        _layer_norm_fwd[(n_rows,)](
            x2, self.layer_norm.weight, self.layer_norm.bias, y,
            n_rows, self._eps, N=N,
        )
        return y.reshape(x.shape)
