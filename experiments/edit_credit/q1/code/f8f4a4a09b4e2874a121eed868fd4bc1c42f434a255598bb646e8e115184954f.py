import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_row_kernel(X, W, B, Out,
                   stride_xr, stride_or,
                   N, eps,
                   BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    xp = X + row * stride_xr + cols
    x = tl.load(xp, mask=mask, other=0.0)

    mean = tl.sum(x, 0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + cols, mask=mask, other=0.0)
    b = tl.load(B + cols, mask=mask, other=0.0)

    y = xc * rstd * w + b
    tl.store(Out + row * stride_or + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps=1e-5):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.eps = float(eps)
        # Match nn.LayerNorm parameter init: weight=1, bias=0.
        self.weight = nn.Parameter(torch.ones(self.embedding_dim))
        self.bias = nn.Parameter(torch.zeros(self.embedding_dim))

    def forward(self, x):
        x_s = torch.squeeze(x)
        N = self.embedding_dim
        out_dtype = x_s.dtype

        need_f32 = (x_s.dtype != torch.float32)
        comp = x_s.to(torch.float32) if need_f32 else x_s

        if comp.dim() == 1:
            rows = 1
            x2 = comp.reshape(1, N)
        else:
            rows = int(comp.numel() // N)
            x2 = comp.reshape(rows, N)

        w32 = self.weight.to(torch.float32)
        b32 = self.bias.to(torch.float32)

        out32 = torch.empty((rows, N), dtype=torch.float32, device=x_s.device)

        BLOCK_N = triton.next_power_of_2(N)
        _ln_row_kernel[(rows,)](
            x2, w32, b32, out32,
            x2.stride(0), out32.stride(0),
            N, self.eps,
            BLOCK_N=BLOCK_N,
        )

        y = out32.to(out_dtype)
        if comp.dim() == 1:
            y = y.reshape(N)
        else:
            y = y.reshape(*x_s.shape)
        return y
