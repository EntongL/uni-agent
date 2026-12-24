import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_kernel(X, Y, M, N, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one column pid, processes rows in tiles sequentially
    col = pid
    acc = tl.zeros((BLOCK_M,), dtype=X.dtype.element_ty)
    for start in tl.range(0, M, BLOCK_M):
        offs = start + tl.arange(0, BLOCK_M)
        mask = offs < M
        xv = tl.load(X + offs * N + col, mask=mask)
        cv = tl.cos(xv)
        # need prefix sum within the tile plus running acc from previous tiles
        # inclusive prefix within tile
        ps = tl.cumsum(cv)
        out = ps + acc
        tl.store(Y + offs * N + col, out, mask=mask)
        # running total of this tile added to acc for next tile
        acc += tl.sum(cv)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_M = 64
        grid = (N,)
        _cos_cumsum_kernel[grid](x, y, M, N, BLOCK_M=BLOCK_M)
        return y
