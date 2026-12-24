import torch
import triton
import triton.language as tl


@triton.jit
def _masked_select_triu_kernel(
    X,
    OUT,
    R,
    C,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    offs = tl.where(mask, offs, 0)

    # triu mask of (R,C) with R <= C: True at (i,j) where j >= i.
    # Row i occupies flat indices [f(i), f(i+1)) with f(i) = i*(2*C - i - 1)//2,
    # row i contributes (C - i) elements, element (i,j) at flat f(i) + (j - i).
    # Invert: i = floor((2*C - 1 - sqrt((2*C - 1)^2 - 8*k)) / 2).
    twoCm1 = 2.0 * C - 1.0
    disc = twoCm1 * twoCm1 - 8.0 * offs.to(tl.float32)
    disc = tl.maximum(disc, 0.0)
    i = (twoCm1 - tl.sqrt(disc)) / 2.0
    i = tl.floor(i).to(tl.int32)
    i = tl.maximum(i, 0)
    i = tl.minimum(i, R - 1)

    # Bounded correction: ensure f(i) <= k < f(i+1).
    for _ in range(8):
        fi = (i * (2 * C - i - 1)) // 2
        fi1 = ((i + 1) * (2 * C - (i + 1) - 1)) // 2
        i = tl.where(fi1 <= offs, i + 1, i)
        i = tl.where(fi > offs, i - 1, i)
    i = tl.maximum(i, 0)
    i = tl.minimum(i, R - 1)

    fi = (i * (2 * C - i - 1)) // 2
    j = i + (offs - fi)

    xval = tl.load(X + i * C + j, mask=mask)
    tl.store(OUT + offs, xval, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R = x.shape[0]
        C = x.shape[1]
        # Row i (0..R-1) contributes (C - i) elements when R <= C.
        # N = R*C - R*(R-1)//2 (== sum_{i=0}^{R-1} (C - i)).
        N = R * C - R * (R - 1) // 2
        out = torch.empty(N, dtype=x.dtype, device=x.device)
        if N <= 0:
            return out
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _masked_select_triu_kernel[grid](x, out, R, C, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
