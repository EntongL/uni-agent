import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    obase = Out + row * N
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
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
        N = shape[-1]
        grid = (x.numel() // N,)
        _cumsum_mish_kernel[grid](x, out, N, BLOCK=1024)
        return out
