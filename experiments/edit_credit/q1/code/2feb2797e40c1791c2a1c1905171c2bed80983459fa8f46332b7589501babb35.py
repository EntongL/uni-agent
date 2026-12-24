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
    B_BLOCK: tl.constexpr,
):
    # each program handles one (i, k) output column, looping over the j (B) axis
    # out[i,k] over j: out[i,j,k] = x[j,i,k] / ( sum_j |x[j,i,k]|^p )^(1/p)
    i = tl.program_id(0)
    k = tl.program_id(1)

    j = tl.arange(0, B_BLOCK)
    mask = j < B
    xvals = tl.load(X + (j * S + i) * D + k, mask=mask, other=0.0)
    absvals = tl.abs(xvals)

    # |v| ** p via exp(p * log(|v|)), guarded against log(0)
    pos = (mask) & (absvals > 0.0)
    logabs = tl.where(pos, tl.log(tl.where(pos, absvals, 1.0)), 0.0)
    term = tl.exp(p * logabs)
    sum_p = tl.sum(term)

    # denom = sum_p ** (1/p); scale = 1 / denom
    scale = tl.exp(-inv_p * tl.log(sum_p))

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
        B_BLOCK = triton.next_power_of_2(B)
        _transpose_normalize_kernel[(S, D)](
            x, out, B, S, D, p, inv_p, B_BLOCK
        )
        return out
