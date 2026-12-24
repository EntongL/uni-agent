import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Y,
                     C,
                     BLOCK_C: tl.constexpr):
    # One program per output element. After a .contiguous() copy the input is
    # channel-last contiguous, so output element `p` (index over (r,s,t)) reads
    # the C contiguous floats X[p*C : p*C+C], reduces them to a max, applies
    # log2 and stores one scalar into Y[p].
    p = tl.program_id(0)
    off_c = tl.arange(0, BLOCK_C)
    val = tl.load(X + p * C + off_c)
    mx = tl.max(val)
    y = tl.log2(mx)
    tl.store(Y + p, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        R, C, S, T = x.shape
        xc = x.contiguous()
        out = torch.empty((R, S, T), device=xc.device, dtype=xc.dtype)
        BLOCK_C = 128
        _max_log2_kernel[(R * S * T,)](xc, out, C, BLOCK_C=BLOCK_C)
        return out
