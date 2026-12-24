import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow(a, e):
    # a ** e via exp/log (a > 0 guaranteed here)
    return tl.exp(e * tl.log(a))


@triton.jit
def _transpose_normalize_kernel(Xp, Outp, S, B, D, p, BLOCK_S: tl.constexpr):
    j = tl.program_id(0)
    k = tl.program_id(1)
    # For a fixed output column (j, k) over the S rows i:
    #   out[i, j, k] = X[j, i, k] / (sum_m |X[m, i, k]|)   (p == 1)
    offs = tl.arange(0, BLOCK_S)
    mask = offs < S
    ptrs = (j * S + offs) * D + k
    vals = tl.load(Xp + ptrs, mask=mask, other=0.0)
    # F.normalize: out = x / (||x||_p + eps), eps = fp32(1e-12)
    xpow = _pow(tl.abs(vals), p)
    l1 = tl.sum(xpow, axis=0)
    norm = _pow(l1, 1.0 / p) + 1e-12
    out = vals / norm
    # output shape (S, B, D): output[i, j, k]
    tl.store(Outp + offs * (B * D) + j * D + k, out, mask=mask)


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
        _transpose_normalize_kernel[(S, D)](
            x, out, S, B, D, self.p, BLOCK_S=BLOCK_S,
        )
        return out
