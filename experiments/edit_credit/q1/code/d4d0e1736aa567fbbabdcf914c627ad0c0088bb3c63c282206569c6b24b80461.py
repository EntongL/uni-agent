import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow(a, e):
    return tl.exp(e * tl.log(a))


@triton.jit
def _transpose_normalize_kernel(Xp, Outp, B, S, D, p, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr):
    # One program handles a (B-row j) x (D-tile) subblock for all S rows i.
    #   X : (B, S, D) contiguous   X[j,i,k] @ (j*S + i)*D + k
    #   out : (S, B, D) contiguous out[i,j,k] @ i*(B*D) + j*D + k
    #   out[i,j,k] = X[j,i,k] / norm[i,k],  norm[i,k] = (sum_m |X[m,i,k]|^p)^(1/p)
    j = tl.program_id(0)
    d0 = tl.program_id(1) * BLOCK_D

    so = tl.arange(0, BLOCK_S)
    do = tl.arange(0, BLOCK_D)
    sm = so < S
    dm = (d0 + do) < D

    # 2D tile (S, D) of X[j, :, d0:d0+BLOCK_D]
    xp = Xp + (j * S + so[:, None]) * D + (d0 + do[None, :])
    x = tl.load(xp, mask=sm[:, None] & dm[None, :], other=0.0)

    # per-column (over the B==j axis) Lp norm -> shape (S, D)
    l1 = tl.sum(_pow(tl.abs(x), p), axis=0)   # (D,)  == sum_m |X[m,i,k]|^p
    norms = _pow(l1, 1.0 / p) + 1e-12         # (D,)
    norms2d = norms[None, :]                  # (1, D) broadcast over S

    out = x / norms2d

    # store tile out[:, j, d0:..] into out (S, B, D)
    op = Outp + so[:, None] * (B * D) + j * D + (d0 + do[None, :])
    tl.store(op, out, mask=sm[:, None] & dm[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        out = torch.empty((S, B, D), dtype=x.dtype, device=x.device)
        BLOCK_S = triton.next_power_of_2(S)
        BLOCK_D = triton.next_power_of_2(D)
        _transpose_normalize_kernel[(B, triton.cdiv(D, BLOCK_D))](
            x, out, B, S, D, self.p,
            BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D,
        )
        return out
