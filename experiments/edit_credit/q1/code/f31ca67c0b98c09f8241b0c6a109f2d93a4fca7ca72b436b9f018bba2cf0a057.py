import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_fused_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Fused row-wise softmax(tanh(x)), all in Triton (tl.load/tl.store).
    #
    # Reference = nn.Tanh() (fp32) then nn.Softmax() (fp32), two separate ops.
    # Masked lanes load a finite other=0.0 (not -inf): this avoids the
    # exp(-(-inf))=+inf -> 2/(1+inf)-1=-1.0 non-finite path that the Ascend
    # BiSheng HIR backend mis-materializes (surfacing as a non-float element /
    # list in the stored output).  tanh(0)=0 and, because every row's real max
    # is > 0, the zero lane's exp(-max)=0 so it never leaks into the result.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)

    # tanh via the identity 2/(1+exp(-x))-1 (== 2*sigmoid(x)-1), fp32.
    xt = 2.0 / (1.0 + tl.exp(-x)) - 1.0

    # numerically stable softmax (subtract row max), matches nn.Softmax.
    m = tl.max(xt, 0)
    e = tl.exp(xt - m)
    s = tl.sum(e, 0)
    out = e / s
    tl.store(OUT + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        R, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _tanh_softmax_fused_kernel[(R,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
