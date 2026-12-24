import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(x_ptr, out_ptr, M, N,
                            BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
                            REPEAT: tl.constexpr):
    pid_c = tl.program_id(0)
    col_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = col_off < N
    rows = tl.arange(0, BLOCK_M)
    # Load [BLOCK_M, BLOCK_C]: row axis is the minor (contiguous) dim, so
    # tl.sort along dim=1 sorts each column independently.
    data = tl.load(x_ptr + rows[:, None] * N + col_off[None, :],
                   mask=mask_c[None, :], other=0.0)  # [BLOCK_M, BLOCK_C]
    sorted_data = tl.sort(data, dim=1)  # [BLOCK_M, BLOCK_C]
    # Scatter each sorted source row s into its contiguous block of REPEAT
    # output rows [s*REPEAT, (s+1)*REPEAT).  Affine index (same form as the
    # load above); out_vals[i, r, c] = sorted_data[i, c] broadcast over r.
    rep = tl.arange(0, REPEAT)  # [REPEAT]
    out_rows = rows[:, None] * REPEAT + rep[None, :]  # [BLOCK_M, REPEAT]
    out_vals = sorted_data[:, None, :]  # [BLOCK_M, 1, BLOCK_C]
    tl.store(out_ptr + out_rows[:, :, None] * N + col_off[None, None, :],
             out_vals, mask=mask_c[None, None, :])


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
        grid = (triton.cdiv(N, BLOCK_C),)
        _sort_and_repeat_kernel[grid](
            x, out, M, N,
            BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, REPEAT=repeat,
        )
        return out
