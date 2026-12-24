import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    obase = Out + row * N
    row_offset = 0.0
    for n0 in range(0, N, BLOCK_N):
        cols = n0 + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
        s = row_offset + tl.cumsum(x, axis=0)
        row_offset += tl.sum(x, axis=0)
        t = s * tl.sigmoid(s)
        tl.store(obase + cols, t.to(Out.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[-1]
        M = x.numel() // N
        BLOCK_N = 128
        _cumsum_mish_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
