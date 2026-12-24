import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_row_kernel(
    X,          # *f32 input, shape (ROWS, N) contiguous
    W,          # *f32 weight (N,)
    Bp,         # *f32 bias   (N,)
    Y,          # *f32 output (ROWS, N)
    N,          # normalized length
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    base_in = X + row * N
    x = tl.load(base_in + offs)
    mean = tl.sum(x, 0) / N
    xc = x - mean
    var = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + offs)
    b = tl.load(Bp + offs)
    y = xc * rstd * w + b
    tl.store(Y + row * N + offs, y)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, (tuple, list)):
            N = int(normalized_shape[-1])
        else:
            N = int(normalized_shape)
        self.N = N
        self._BLOCK_N = triton.next_power_of_2(N)
        # nn.LayerNorm defaults: weight=1, bias=0, eps=1e-5
        self.weight = nn.Parameter(torch.ones(N))
        self.bias = nn.Parameter(torch.zeros(N))
        self.eps = 1e-5

    def forward(self, x):
        N = self.N
        rows = x.numel() // N
        Y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        _ln_row_kernel[(rows,)](
            x, self.weight, self.bias, Y, N, self.eps, BLOCK_N=self._BLOCK_N)
        return Y
