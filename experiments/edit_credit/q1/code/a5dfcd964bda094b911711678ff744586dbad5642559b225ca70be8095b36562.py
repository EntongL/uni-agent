import torch
import triton
import triton.language as tl


@triton.jit
def _tril_clamp_min_kernel(
    X_ptr, OUT_ptr,
    M, N,
    diagonal, min_val,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = rm < M
    mask_n = rn < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    # Load input tile
    x_ptrs = X_ptr + rm[:, None] * N + rn[None, :]
    x = tl.load(x_ptrs, mask=mask_2d, other=0.0)

    # tril mask: keep element if col <= row + diagonal  i.e. rn <= rm + diagonal
    tril_mask = (rn[None, :] <= rm[:, None] + diagonal) & mask_2d

    # Apply tril: set upper triangle to 0
    x_tril = tl.where(tril_mask, x, 0.0)

    # clamp_min
    x_out = tl.maximum(x_tril, tl.full((), min_val, dtype=x_tril.dtype))

    # Store
    out_ptrs = OUT_ptr + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, x_out, mask=mask_2d)


class ModelNew(torch.nn.Module):
    def __init__(self, size: tuple, diagonal: int = 0, min_val: float = 0.0):
        super().__init__()
        self.size = size
        self.diagonal = diagonal
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape[0], x.shape[1]
        out = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(max(M, 1))
        BLOCK_N = triton.next_power_of_2(max(N, 1))
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _tril_clamp_min_kernel[grid](
            x, out,
            M, N,
            self.diagonal, self.min_val,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
