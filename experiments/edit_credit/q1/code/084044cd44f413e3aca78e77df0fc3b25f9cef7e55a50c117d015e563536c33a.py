import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_row_kernel(X, OUT, M, N,
                                BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    if row >= M:
        return
    base_in = X + row * N
    base_out = OUT + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # Load the full row with -inf padding so masked lanes never affect max/sum.
    x = tl.load(base_in + offs, mask=mask, other=float('-inf'))
    mx = tl.max(x, 0)
    # Guard against an all-masked row (cannot happen since N>=1) -> exp(0)=1.
    emx = tl.where(mx == float('-inf'), 0.0, mx)
    e = tl.exp(x - emx)
    s = tl.sum(e, 0)
    rs = tl.where(s == 0.0, 1.0, 1.0 / s)
    sm = e * rs                      # softmax over dim=1
    sig = 1.0 / (1.0 + tl.exp(-sm))  # sigmoid
    tl.store(base_out + offs, sig, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x2 = x.contiguous()
        M, N = x2.shape
        out = torch.empty_like(x2)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_sigmoid_row_kernel[(M,)](x2, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
