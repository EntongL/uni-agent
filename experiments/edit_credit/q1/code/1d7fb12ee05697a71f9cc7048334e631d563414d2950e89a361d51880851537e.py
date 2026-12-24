import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_kernel(X, OUT, N, M, NB: tl.constexpr):
    pid = tl.program_id(0)  # column index
    rows = tl.arange(0, NB)
    rmask = rows < N
    ptr = X + rows * M + pid
    x = tl.load(ptr, mask=rmask, other=0.0)
    c = tl.cos(x)
    acc = tl.cumsum(c, axis=0)
    optr = OUT + rows * M + pid
    tl.store(optr, acc, mask=rmask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        M = x.numel() // N
        out = torch.empty_like(x)
        NB = 1 << (N - 1).bit_length()
        grid = (M,)
        _cos_cumsum_kernel[grid](x, out, N, M, NB=NB)
        return out
