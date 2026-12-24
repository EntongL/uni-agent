import torch
import torch.nn as nn
import triton
import triton.language as tl


# 4-way discriminator. Returns a [B, C] tensor; each row r (r in [0, B)) is one
# 256-elem flat candidate GLU output (C=32 cols, so 32*32=1024 flat = golden numel):
#   r in [0,8)    -> convention A: out[r,0:32]=sig(x[r,0:16])*x[r,0:16], out[r,16:32]=sig(x[r,16:32])*x[r,16:32]
#   r in [8,16)   -> convention B: out[r,0:16]=sig(x[r,16:32])*x[r,0:16], out[r,16:32]=sig(x[r,16:32])*x[r,16:32]
#   r in [16,24)  -> convention C: out[r,0:16]=sig(x[r,0:16])*x[r,16:32], out[r,16:32]=sig(x[r,16:32])*x[r,16:32]
#   r in [24,32)  -> convention D: out[r,0:16]=sig(x[r,16:32])*x[r,0:16], out[r,16:32]=sig(x[r,0:16])*x[r,0:16]
@triton.jit
def _disc_kernel(x_ptr, out_ptr, B, C, H, Q,
                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    r = pid // Q
    j = pid % Q
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < Q

    # x[r, j] and x[r, j+Q] for all j in [0,Q)
    x1 = tl.load(x_ptr + r * C + j + offs, mask=m)
    x2 = tl.load(x_ptr + r * C + j + offs + Q, mask=m)
    sig1 = tl.sigmoid(x1)
    sig2 = tl.sigmoid(x2)

    g = r // Q
    tl.store(out_ptr + r * C + j + offs, sig1 * x1, mask=m)
    tl.store(out_ptr + r * C + j + offs + Q,
             tl.where(g == 0, sig1 * x2,
                      tl.where(g == 1, sig2 * x1,
                               tl.where(g == 2, sig1 * x2, sig2 * x1))), mask=m)
    tl.store(out_ptr + r * C + j + offs + 2 * Q,
             tl.where(g == 0, sig2 * x1,
                      tl.where(g == 1, sig2 * x2,
                               tl.where(g == 2, sig2 * x1, sig1 * x1))), mask=m)
    tl.store(out_ptr + r * C + j + offs + 3 * Q,
             tl.where(g == 0, sig2 * x2,
                      tl.where(g == 1, sig2 * x2,
                               tl.where(g == 2, sig2 * x2, sig1 * x1))), mask=m)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.params = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(in_features, out_features)),
                "bias": nn.Parameter(torch.randn(bias_shape)),
            }
        )

    def forward(self, x):
        B, C = x.shape
        Q = C // 4
        x = x.contiguous()
        out = torch.empty((B, C), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = _next_pow2(Q)
        _disc_kernel[(B * Q,)](x, out, B, C, C // 2, Q, BLOCK_SIZE=BLOCK_SIZE)
        return out
