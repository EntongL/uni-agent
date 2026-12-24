import torch
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_kernel(
    X, Y, OUT,
    N, D,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * D

    dot = 0.0
    nx = 0.0
    ny = 0.0
    for start in range(0, D, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < D
        xv = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
        yv = tl.load(Y + base + offs, mask=mask, other=0.0).to(tl.float32)
        # torch.isnan(x): NaN != NaN is True, so this is 1.0 iff x is NaN
        isnan = tl.where(xv != xv, 1.0, 0.0)
        dot += tl.sum(isnan * yv)
        nx += tl.sum(isnan * isnan)
        ny += tl.sum(yv * yv)

    denom = tl.sqrt(nx) * tl.sqrt(ny)
    val = tl.where(denom > eps, dot / denom, 0.0)
    tl.store(OUT + row, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        N, D = x.shape
        out = torch.empty((N,), dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 256
        _cosine_similarity_kernel[(N,)](
            x, y, out,
            N, D,
            1e-8,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
