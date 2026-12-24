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

    # tril condition: j <= i + diagonal  =>  offs_n <= offs_m + diagonal
    tril_mask = (offs_n[None, :] <= offs_m[:, None] + diagonal) & mask_2d

    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask_2d, other=0.0)

    # Where tril_mask is false, value is 0 (tril zeroed it)
    x_tril = tl.where(tril_mask, x, 0.0)

    # clamp_min: max(x_tril, min_val)
    result = tl.maximum(x_tril, min_val)

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=mask_2d)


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
