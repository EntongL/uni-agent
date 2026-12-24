import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(
    X, O,
    B, S, D,
    P: tl.constexpr,
    S_BLOCK: tl.constexpr,
):
    # out[i,j,k] = t[i,j,k] / sqrt(sum_s t[s,j,k]^P)
    # where t = transpose(x,0,1) so t[s,j,k] = x[j,s,k]
    j = tl.program_id(0)
    k = tl.program_id(1)
    i = tl.arange(0, S_BLOCK)
    smask = i < S
    # axis-0 (S) norm over t[s,j,k] = x[j,s,k]
    xvals = tl.load(X + (j * S + i) * D + k, mask=smask, other=0.0)
    pn = tl.abs(xvals) ** P
    ssum = tl.sum(pn, axis=0)
    denom = tl.sqrt(ssum)
    denom = tl.where(denom > 0, denom, 1.0)
    # t[i,j,k] = x[j,i,k]
    tvals = tl.load(X + (j * S + i) * D + k, mask=smask, other=0.0)
    outvals = tvals / denom
    tl.store(O + (i * B + j) * D + k, outvals, mask=smask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = float(p)

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        out = torch.empty((S, B, D), device=x.device, dtype=x.dtype)
        S_BLOCK = triton.next_power_of_2(S)
        _transpose_normalize_kernel[(B, D)](
            x, out, B, S, D, self.p, S_BLOCK,
        )
        return out
