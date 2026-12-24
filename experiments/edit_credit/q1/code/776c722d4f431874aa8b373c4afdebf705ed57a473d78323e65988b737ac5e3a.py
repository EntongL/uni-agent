import torch
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(out_ptr, x_ptr, B, H, W, s0, s1, TILE_W: tl.constexpr, TILE_ROWS: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_rows = B * H
    rows_per_prog = total_rows // num_progs
    base_row = pid * rows_per_prog
    for r in range(base_row, base_row + rows_per_prog, TILE_ROWS):
        row_idx = r + tl.arange(0, TILE_ROWS)
        i = row_idx // H
        j = row_idx % H
        src_i = (i - s0) % B
        src_j = (j - s1) % H
        # 2D indexing: rows x W
        row_offsets = (src_i * H + src_j) * W
        out_row_offsets = (i * H + j) * W
        k = tl.arange(0, TILE_W)
        # broadcast: row_offsets[:, None] + k[None, :]
        src_ptrs = x_ptr + row_offsets[:, None] + k[None, :]
        out_ptrs = out_ptr + out_row_offsets[:, None] + k[None, :]
        vals = tl.load(src_ptrs)
        tl.store(out_ptrs, vals)


class ModelNew(torch.nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        _roll_kernel[(256,)](out, x, B, H, W, self.shift[0], self.shift[1], TILE_W=256, TILE_ROWS=8)
        return out
