import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, D, K, BLOCK: tl.constexpr):
    # x: (R0, D, K) logical; cumsum along D (dim=1, size 3).
    # Each program handles one R0 row, looping over k tiles.
    r = tl.program_id(0)
    base = X + r * D * K
    obase = Out + r * D * K
    for k0 in range(0, K, BLOCK):
        cols = k0 + tl.arange(0, BLOCK)
        mask = cols < K
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for d in range(0, D):
            v = tl.load(base + d * K + cols, mask=mask, other=0.0).to(tl.float32)
            acc += v
            h = tl.sigmoid(acc)
            res = acc * h
            tl.store(obase + d * K + cols, res.to(Out.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        D = shape[1]
        K = 1
        for i in range(2, len(shape)):
            K *= shape[i]
        R0 = shape[0]
        grid = (R0,)
        _cumsum_mish_kernel[grid](x, out, D, K, BLOCK=1024)
        return out
