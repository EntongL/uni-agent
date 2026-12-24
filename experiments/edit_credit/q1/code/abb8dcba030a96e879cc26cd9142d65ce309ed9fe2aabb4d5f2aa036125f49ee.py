import torch
import triton
import triton.language as tl


@triton.jit
def _maxlog2_kernel(X, Out, M, D1, M2, M3,
                    BLOCK: tl.constexpr, MAX_PER_TILE: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < M
    x = tl.load(X + offs, mask=mask)

    i = offs
    r = i % M3
    i2 = i // M3
    c = i2 % M2
    n = i2 // M2
    d1 = offs // M3

    row = n * M2 * M3 + c * M3 + r
    v = tl.where(d1 == MAX_PER_TILE, -1e30, x)
    m = tl.max(v, axis=0)
    m = tl.log2(m)
    tl.store(Out + row, m, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        D0, D1, D2, D3 = x.shape
        # Move the max-reduction dim (1) to the innermost contiguous axis.
        xp = x.permute(0, 2, 3, 1)  # [D0, D2, D3, D1]
        M = D0 * D2 * D3 * D1
        out = torch.empty((D0, 1, D2, D3), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        grid = ((M + BLOCK - 1) // BLOCK,)
        _maxlog2_kernel[grid](xp, out, M, D1, D2, D3,
                             BLOCK=BLOCK, MAX_PER_TILE=(BLOCK - 1))
        return out
