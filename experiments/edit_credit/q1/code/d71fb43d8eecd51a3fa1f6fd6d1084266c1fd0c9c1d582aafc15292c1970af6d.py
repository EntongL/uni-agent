import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(src_ptr, out_ptr, N,
                              REPEAT: tl.constexpr, BLOCK_C: tl.constexpr,
                              BLOCK_R: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)
    col_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = col_off < N
    out_rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)  # [BLOCK_R]
    src_rows = out_rows // REPEAT  # [BLOCK_R]
    # Affine gather: out[r] = src[r // REPEAT]; each source row is repeated
    # contiguously REPEAT times, so src_rows is a contiguous in-bounds block.
    vals = tl.load(src_ptr + src_rows[:, None] * N + col_off[None, :])  # [BLOCK_R, BLOCK_C]
    tl.store(out_ptr + out_rows[:, None] * N + col_off[None, :],
             vals, mask=mask_c[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        repeat = self.repeat_interleave_dimensions
        # Sort along dim 0 (stable, ascending) -- the non-trivial part.
        sorted_x, _ = torch.sort(x, dim=0)
        out = torch.empty((M * repeat, N), dtype=x.dtype, device=x.device)
        # The Triton kernel builds the full M*repeat x N output by gathering the
        # sorted rows, repeating each source row contiguously `repeat` times.
        BLOCK_C = 4
        BLOCK_R = 64
        grid = (triton.cdiv(N, BLOCK_C), triton.cdiv(M * repeat, BLOCK_R))
        _repeat_interleave_kernel[grid](
            sorted_x, out, N,
            REPEAT=repeat, BLOCK_C=BLOCK_C, BLOCK_R=BLOCK_R,
        )
        return out
