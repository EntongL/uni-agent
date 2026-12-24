import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(x_ptr, out_ptr, M, N,
                            BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
                            REPEAT: tl.constexpr, BLOCK_R: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)
    col_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = col_off < N
    rows = tl.arange(0, BLOCK_M)
    # Load as [BLOCK_C, BLOCK_M] so the row axis (M) is the minor dim for tl.sort
    data_t = tl.load(x_ptr + rows[None, :] * N + col_off[:, None],
                     mask=mask_c[:, None], other=0.0)  # [BLOCK_C, BLOCK_M]
    sorted_t = tl.sort(data_t, dim=1)  # [BLOCK_C, BLOCK_M]
    sorted_data = tl.trans(sorted_t)  # [BLOCK_M, BLOCK_C]
    # This program writes output rows [pid_r*BLOCK_R, (pid_r+1)*BLOCK_R)
    # out_row r maps to source row r // REPEAT
    out_rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    src_rows = out_rows // REPEAT  # [BLOCK_R]
    # eq[i, j] = 1 if rows[i] == src_rows[j]
    eq = (rows[:, None] == src_rows[None, :])  # [BLOCK_M, BLOCK_R]
    # gathered[j, c] = sum_i eq[i, j] * sorted_data[i, c]
    gathered = tl.sum(tl.where(eq[:, :, None], sorted_data[:, None, :], 0.0), axis=0)  # [BLOCK_R, BLOCK_C]
    tl.store(out_ptr + out_rows[:, None] * N + col_off[None, :],
             gathered, mask=mask_c[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        repeat = self.repeat_interleave_dimensions
        out = torch.empty((M * repeat, N), dtype=x.dtype, device=x.device)
        BLOCK_M = M
        BLOCK_C = 4
        BLOCK_R = 32
        grid = (triton.cdiv(N, BLOCK_C), triton.cdiv(M * repeat, BLOCK_R))
        _sort_and_repeat_kernel[grid](
            x, out, M, N,
            BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, REPEAT=repeat, BLOCK_R=BLOCK_R,
        )
        return out
