import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_flat_kernel(X, W, B, Out, eps,
                    TOTAL, N,
                    BLOCK_N: tl.constexpr):
    # Each program handles one output ROW of N consecutive feature elements.
    # Rows are laid out contiguously: row r occupies flat [r*N, r*N+N).
    r = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mcol = cols < N

    base = r * N
    load_m = base + cols < TOTAL
    x = tl.load(X + base + cols, mask=load_m, other=0.0)

    mean = tl.sum(x, 0) / N
    xc = tl.where(mcol, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + cols, mask=mcol, other=0.0)
    b = tl.load(B + cols, mask=mcol, other=0.0)

    y = xc * rstd * w + b
    tl.store(Out + base + cols, y, mask=load_m)


def _squeezed_shape(shape):
    sq = [int(d) for d in shape if int(d) != 1]
    if len(sq) == 0:
        sq = [1]
    return sq


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps=1e-5):
        super().__init__()
        self.N = int(embedding_dim)
        self.eps = float(eps)
        # Match nn.LayerNorm parameter init: weight=1, bias=0.
        self.weight = nn.Parameter(torch.ones(self.N, device='cpu'))
        self.bias = nn.Parameter(torch.zeros(self.N, device='cpu'))

    def forward(self, x):
        N = self.N
        sq = _squeezed_shape(tuple(x.shape))
        numel = int(x.numel())
        rows = numel // N
        if rows == 0:
            rows = 1

        dev = x.device
        xf = x if x.is_contiguous() else x.contiguous()
        x32 = xf if xf.dtype == torch.float32 else xf.to(torch.float32)
        w32 = self.weight.to(torch.float32).to(dev)
        b32 = self.bias.to(torch.float32).to(dev)

        out_flat = torch.empty(numel, dtype=torch.float32, device=dev)

        BLOCK_N = triton.next_power_of_2(N)
        _ln_flat_kernel[(rows,)](
            x32, w32, b32, out_flat, self.eps, numel, N,
            BLOCK_N=BLOCK_N,
        )

        res = out_flat.to(x.dtype)
        if sq != [numel]:
            res = res.view(*sq)
        return res
