import torch
import triton
import triton.language as tl


# cummin along dim=0 for a 2D tensor x of shape (M, N).
# out[i, j] = min(x[0, j], x[1, j], ..., x[i, j])
# The sequential dependency is along rows (dim 0). We vectorize over columns
# (dim 1) with a block of width BLOCK_C and loop sequentially over rows.
@triton.jit
def _cummin_dim0_kernel(X, OUT, M, N, BLOCK_C: tl.constexpr):
    pid_c = tl.program_id(0)
    c0 = pid_c * BLOCK_C
    c_idx = c0 + tl.arange(0, BLOCK_C)
    cmask = c_idx < N
    # running minimum over columns, carried across the row loop
    running_min = tl.full((BLOCK_C,), float("inf"), X.dtype.element_ty)
    for m in tl.range(0, M):
        vals = tl.load(X + m * N + c_idx, mask=cmask, other=float("inf"))
        running_min = tl.minimum(running_min, vals)
        tl.store(OUT + m * N + c_idx, running_min, mask=cmask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        # choose a column block width that divides cleanly and gives enough programs
        BLOCK_C = 32
        if N % BLOCK_C != 0:
            BLOCK_C = 1
            while BLOCK_C < N and N % BLOCK_C != 0 and BLOCK_C * 2 <= N:
                # fall back to next divisor-free safe width handled by mask anyway
                BLOCK_C *= 2
        grid = (triton.cdiv(N, BLOCK_C),)
        _cummin_dim0_kernel[grid](x, out, M, N, BLOCK_C=BLOCK_C)
        return out
