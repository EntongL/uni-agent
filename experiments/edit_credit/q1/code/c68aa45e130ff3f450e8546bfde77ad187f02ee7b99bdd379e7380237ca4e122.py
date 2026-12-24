import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_fmod_kernel(X, BIAS, OUT,
                          R_ROWS, C,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row0 = tl.program_id(0) * BLOCK_M
    col0 = tl.program_id(1) * BLOCK_N

    rm = row0 + tl.arange(0, BLOCK_M)
    rn = col0 + tl.arange(0, BLOCK_N)
    mask_m = rm < R_ROWS
    mask_n = rn < C

    offs = rm[:, None] * C + rn[None, :]
    xptr = X + offs
    xb = tl.load(xptr, mask=mask_m[:, None] & mask_n[None, :], other=0.0)

    # Softplus default: beta=1, threshold=20. log(1+exp(x)) for x<thr else x.
    thr = 20.0
    sp = tl.where(xb < thr, tl.log(1.0 + tl.exp(xb)), xb)

    bptr = BIAS + rn
    bias = tl.load(bptr, mask=mask_n, other=0.0)[None, :]

    # fmod(a, b) = a - trunc(a/b) * b  (matches torch.fmod semantics/sign)
    q = sp / bias
    truncq = tl.where(q >= 0, tl.floor(q), tl.ceil(q))
    res = sp - truncq * bias

    optr = OUT + offs
    tl.store(optr, res, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.input_size = input_size
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        R, C = x.shape
        BLOCK_M = 16
        BLOCK_N = 64
        grid = (triton.cdiv(R, BLOCK_M), triton.cdiv(C, BLOCK_N))
        _softplus_fmod_kernel[grid](x, self.bias, out, R, C,
                                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
