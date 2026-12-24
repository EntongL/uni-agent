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

    # Row i (0..R-1) contributes (C - i) elements (R <= C); row i spans flat
    # [f(i), f(i+1)) with f(i) = i*(2*C - i - 1)//2, f(R) = N. For flat index
    # k in [0, N-1], i = f^{-1}(k) = floor(C - 0.5 - sqrt(0.25 + N - k)),
    # the unique row with f(i) <= k < f(i+1). j = k - f(i) >= i.
    d = tl.sqrt((N - offs).to(tl.float32) + 0.25)
    i = tl.math.floor((C - 0.5) - d).to(tl.int32)
    fi = (i * (2 * C - i - 1)) // 2
    j = offs - fi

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
