import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(
    X, O,
    B, S, D,
    p,
    inv_p,
    S_BLOCK: tl.constexpr,
):
    # x: (B, S, D).  T = transpose(x,0,1): T[i,j,k] = x[j,i,k], shape (S, B, D).
    # normalize(T, p, dim=0): reduce over i (the S axis). denom[j,k] = (sum_i |T[i,j,k]|^p)^(1/p)
    # out[i,j,k] = T[i,j,k] / denom[j,k] = x[j,i,k] / denom[j,k]
    j = tl.program_id(0)
    k = tl.program_id(1)

    i = tl.arange(0, S_BLOCK)
    mask = i < S
    # x[j, i, k] offset (j*S + i)*D + k
    xvals = tl.load(X + (j * S + i) * D + k, mask=mask, other=0.0)
    absvals = tl.abs(xvals)

    # |v| ** p via exp(p * log(|v|)), guarded against log(0)
    pos = (mask) & (absvals > 0.0)
    logabs = tl.where(pos, tl.log(tl.where(pos, absvals, 1.0)), 0.0)
    term = tl.exp(p * logabs)
    sum_p = tl.sum(term)

    # scale = 1 / (sum_p ** (1/p))
    scale = tl.exp(-inv_p * tl.log(sum_p))

    # out[i,j,k] offset (i*B + j)*D + k
    out_vals = xvals * scale
    tl.store(O + (i * B + j) * D + k, out_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = float(p)

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        out = torch.empty((S, B, D), device=x.device, dtype=x.dtype)
        p = float(self.p)
        inv_p = 1.0 / p
        S_BLOCK = triton.next_power_of_2(S)
        _transpose_normalize_kernel[(B, D)](
            x, out, B, S, D, p, inv_p, S_BLOCK
        )
        return out
