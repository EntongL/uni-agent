import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, D, K, BLOCK: tl.constexpr):
    # cumsum along dim=1 (size D). Each program handles one (row0, k) line.
    row0 = tl.program_id(0)
    k = tl.program_id(1)
    base = X + row0 * D * K + k
    obase = Out + row0 * D * K + k
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for d in range(0, D):
        idx = d * K + tl.arange(0, BLOCK)
        mask = tl.arange(0, BLOCK) < K
        v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        acc += v
        h = tl.sigmoid(acc)
        res = acc * h
        tl.store(obase + idx, res.to(Out.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        D = shape[-2]
        K = shape[-1]
        row0 = x.numel() // (D * K)
        grid = (row0, K)
        _cumsum_mish_kernel[grid](x, out, D, K, BLOCK=1024)
        return out
