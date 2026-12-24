import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, D, K, BLOCK: tl.constexpr):
    # x: (R0, D, K) logical; cumsum along D (dim=1, size 3).
    # Grid: (R0, K/BLOCK). Each program handles one (r, k-tile).
    r = tl.program_id(0)
    kt = tl.program_id(1)
    cols = kt * BLOCK + tl.arange(0, BLOCK)
    mask = cols < K
    base = X + r * D * K
    obase = Out + r * D * K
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
        BLOCK = 1024
        ktiles = (K + BLOCK - 1) // BLOCK
        grid = (R0, ktiles)
        _cumsum_mish_kernel[grid](x, out, D, K, BLOCK=BLOCK)
        return out
