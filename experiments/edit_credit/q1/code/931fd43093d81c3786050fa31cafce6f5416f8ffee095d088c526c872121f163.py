import torch
import triton
import triton.language as tl


@triton.jit
def _tril_clamp_min_2d_kernel(
    X_ptr, OUT_ptr,
    M, N,
    diagonal, min_val,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    row_start = pid_m * BM
    col_start = pid_n * BN

    rows = row_start + tl.arange(0, BM)
    cols = col_start + tl.arange(0, BN)

    row_mask = rows < M
    col_mask = cols < N
    mask2d = row_mask[:, None] & col_mask[None, :]

    offsets = rows[:, None] * N + cols[None, :]
    x_val = tl.load(X_ptr + offsets, mask=mask2d, other=0.0)

    # tril condition: column_index <= row_index + diagonal
    keep = (cols[None, :] <= (rows[:, None] + diagonal))
    masked_x = tl.where(keep & mask2d, x_val, 0.0)

    # clamp_min: result = max(value, min_val)
    result = tl.where(masked_x < min_val, min_val, masked_x)

    tl.store(OUT_ptr + offsets, result, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, size: tuple, diagonal: int = 0, min_val: float = 0.0):
        super().__init__()
        self.size = size
        self.diagonal = diagonal
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)

        grid_m = triton.cdiv(M, BM)
        grid_n = triton.cdiv(N, BN)

        _tril_clamp_min_2d_kernel[(grid_m, grid_n)](
            x, out,
            M, N,
            self.diagonal, self.min_val,
            BM=BM,
            BN=BN,
        )
        return out
