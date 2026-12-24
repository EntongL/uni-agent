import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_prod_kernel(X, W, B, Out,
                    S, eps,
                    BLOCK_S: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * S
    offs = tl.arange(0, BLOCK_S)
    mask = offs < S

    x = tl.load(base + offs, mask=mask, other=0.0)

    # mean
    x_mean = tl.sum(x, 0) / S
    xc = tl.where(mask, x - x_mean, 0.0)

    # variance (population)
    var = tl.sum(xc * xc, 0) / S
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)

    y = xc * rstd * w + b

    # product along dim=1 via pairwise log-domain reduction (no tl.prod).
    # y = prod(y) = exp(sum(log|y|)) * prod(sign(y)); masked lanes are exactly 0.
    y = tl.where(mask, y, 0.0)
    logmag = tl.where(y != 0.0, tl.log(tl.abs(y)), 0.0)
    signbit = tl.where(y < 0.0, 1, 0)
    nlog = tl.sum(logmag, 0)
    negs = tl.sum(signbit, 0)
    prod = tl.exp(nlog)
    prod = tl.where((negs % 2) == 1, -prod, prod)

    # output is (B,): reference squeezes the size-1 trailing dim of keepdim prod.
    tl.store(Out + row, prod)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, (tuple, list)):
            seq_len = int(normalized_shape[0])
        else:
            seq_len = int(normalized_shape)
        self.seq_len = seq_len
        self.weight = nn.Parameter(torch.ones(seq_len))
        self.bias = nn.Parameter(torch.zeros(seq_len))
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        S = self.seq_len
        out = torch.empty((B,), device=x.device, dtype=x.dtype)

        BLOCK_S = triton.next_power_of_2(S)
        _ln_prod_kernel[(B,)](
            x, self.weight, self.bias, out,
            S, self.eps,
            BLOCK_S=BLOCK_S,
        )
        return out
