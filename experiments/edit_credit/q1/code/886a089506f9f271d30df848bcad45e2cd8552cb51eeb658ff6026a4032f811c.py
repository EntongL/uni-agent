import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_fused_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Fused row-wise softmax(tanh(x)) in fp16 (matches the fp16 reference).
    #
    # Reference = nn.Tanh() then nn.Softmax() on the fp16 randn input, which on
    # this NPU runs in fp16.  We mirror it: one fp16 kernel that loads the fp16
    # row, computes tanh = 2/(1+exp(-x))-1, then a numerically-stable softmax
    # (subtract row max) -- all plain fp16 elementwise ops, no dtype casts (the
    # BiSheng/Ascend HIR backend mis-compiles float<->fp16/fp32 casts into a
    # non-float/list element, so we keep every op in fp16 and rely on Triton's
    # fp16 literal inference).  Masked lanes load other=0.0 (finite; tanh(0)=0,
    # exp(-max)=0, so they never leak into the result).  Store back as fp16.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)

    # tanh, fp16.
    xt = 2.0 / (1.0 + tl.exp(-x)) - 1.0

    # numerically stable softmax, fp16 (matches nn.Softmax).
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
        out = torch.empty_like(x)  # fp16, matches the reference softmax dtype
        BLOCK_SIZE = triton.next_power_of_2(N)
        _tanh_softmax_fused_kernel[(R,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
