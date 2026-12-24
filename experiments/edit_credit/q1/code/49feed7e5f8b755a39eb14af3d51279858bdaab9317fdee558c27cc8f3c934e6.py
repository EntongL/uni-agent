import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out,
                        K,
                        BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * K
    total = tl.zeros((), dtype=tl.float32)
    for j0 in range(0, K, BLOCK):
        offs = j0 + tl.arange(0, BLOCK)
        m = offs < K
        x = tl.load(X + base + offs, mask=m, other=0.0).to(tl.float32)
        total += tl.sum(x, axis=0)
    for j0 in range(0, K, BLOCK):
        offs = j0 + tl.arange(0, BLOCK)
        m = offs < K
        x = tl.load(X + base + offs, mask=m, other=0.0).to(tl.float32)
        out = total * tl.sigmoid(x)
        tl.store(Out + base + offs, out.to(Out.dtype.element_ty), mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        K = x.shape[1]
        _cumsum_mish_kernel[(256,)](x, out, K, BLOCK=256)
        return out
