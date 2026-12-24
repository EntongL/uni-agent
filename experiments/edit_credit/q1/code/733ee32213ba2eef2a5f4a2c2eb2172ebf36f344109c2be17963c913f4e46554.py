import torch
import triton
import triton.language as tl


@triton.jit
def _tril_clamp_min_kernel(
    X_ptr, OUT_ptr,
    M, N,
    diagonal, min_val,
    BLOCK_SIZE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    # tril mask: keep element if n <= m + diagonal  (col <= row + diagonal)
    tril_mask = offs_n[None, :] <= (offs_m[:, None] + diagonal)

    full_mask = mask_2d & tril_mask

    x = tl.load(X_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask_2d, other=0.0)

    # Apply tril: set upper triangle to 0
    x_tril = tl.where(tril_mask, x, 0.0)

    # Apply clamp_min
    x_out = tl.maximum(x_tril, min_val)

    # But clamp_min should only apply where tril kept the value?
    # Actually torch.tril sets upper triangle to 0, then clamp_min clamps all elements.
    # So upper triangle becomes max(0, min_val) = 0 if min_val <= 0, or min_val if min_val > 0
    # Wait, let me re-check: torch.tril(x, diagonal=d) sets elements above the d-th diagonal to 0.
    # Then torch.clamp_min(x, min=min_val) clamps all elements to be at least min_val.
    # So the result is: where tril kept x -> max(x, min_val), where tril zeroed -> max(0, min_val)

    # Actually the full_mask approach: we need to store everywhere in the output tile
    # Let me just compute correctly:
    # result = max(tril(x), min_val) where tril(x) = x if (n <= m+diag) else 0

    store_mask = mask_2d
    tl.store(OUT_ptr + offs_m[:, None] * N + offs_n[None, :], x_out, mask=store_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size: tuple, diagonal: int = 0, min_val: float = 0.0):
        super().__init__()
        self.size = size
        self.diagonal = diagonal
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        out = torch.empty_like(x)

        BLOCK_SIZE = 16
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _tril_clamp_min_kernel[grid](
            x, out,
            M, N,
            self.diagonal, self.min_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
