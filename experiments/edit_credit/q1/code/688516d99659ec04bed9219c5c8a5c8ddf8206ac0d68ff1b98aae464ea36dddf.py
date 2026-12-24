import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(x_ptr, out_ptr, M, N,
                            BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
                            REPEAT: tl.constexpr):
    pid = tl.program_id(0)
    col_off = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = col_off < N
    rows = tl.arange(0, BLOCK_M)
    # Load as [BLOCK_C, BLOCK_M] so the row axis (M) is the minor dim for tl.sort
    data_t = tl.load(x_ptr + rows[None, :] * N + col_off[:, None],
                     mask=mask_c[:, None], other=0.0)  # [BLOCK_C, BLOCK_M]
    sorted_t = tl.sort(data_t, dim=1)  # [BLOCK_C, BLOCK_M]
    sorted_data = tl.trans(sorted_t)  # [BLOCK_M, BLOCK_C]
    # repeat_interleave along dim 0 by REPEAT
    expanded = tl.broadcast_to(sorted_data[:, None, :], [BLOCK_M, REPEAT, BLOCK_C])
    gathered = tl.reshape(expanded, [BLOCK_M * REPEAT, BLOCK_C])
    out_rows = tl.arange(0, BLOCK_M * REPEAT)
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
        grid = (triton.cdiv(N, BLOCK_C),)
        _sort_and_repeat_kernel[grid](
            x, out, M, N,
            BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, REPEAT=repeat,
        )
        return out
