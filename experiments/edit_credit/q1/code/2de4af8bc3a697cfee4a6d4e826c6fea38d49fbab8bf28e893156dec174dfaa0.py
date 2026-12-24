import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_col_kernel(X, OUT, M, N, BM: tl.constexpr):
    col = tl.program_id(0)
    base_x = X + col
    base_o = OUT + col
    for start in range(0, M, BM):
        offs = start + tl.arange(0, BM)
        msk = offs < M
        c = tl.load(base_x + offs * N, mask=msk, other=0.0)
        c = tl.cos(c)
        cs = tl.cumsum(c, 0)
        tl.store(base_o + offs * N, cs, mask=msk)


def _launch(x, out, M, N, BM):
    grid = (N,)
    _cos_cumsum_col_kernel[grid](x, out, M, N, BM=BM)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        _launch(x, out, M, N, 64)
        return out
