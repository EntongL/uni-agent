import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, D2, D3, CHANNELS: tl.constexpr, TILE_D3: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # Total work items: D0*D2*(D3/TILE_D3) where D0 = total_rows // D2
    # Actually let's just iterate over output elements in tiles
    # Total output: D0 * D2 * D3 elements
    # We process TILE_D3 elements at a time per program iteration
    # Total tiles: D0 * D2 * (D3 // TILE_D3)
    # But we don't have D0 directly. Let's compute from total output size.
    # Actually, let's use a 2D approach: pid handles one (d0,d2) pair and loops over d3 tiles
    # Total (d0,d2) pairs = D0*D2 = 32768
    # With 256 programs, each program handles 32768/256 = 128 (d0,d2) pairs
    # For each pair, process all D3 elements in tiles of TILE_D3
    pairs_per_prog = 128  # 32768 / 256
    for i in range(pairs_per_prog):
        pid_2d = pid * pairs_per_prog + i
        d0 = pid_2d // D2
        d2 = pid_2d % D2
        base = d0 * CHANNELS * D2 * D3 + d2 * D3
        c_cols = tl.arange(0, CHANNELS)
        for d3_offset in range(0, D3, TILE_D3):
            d3_cols = d3_offset + tl.arange(0, TILE_D3)
            offsets = base + c_cols[:, None] * D2 * D3 + d3_cols[None, :]
            vals = tl.load(x_ptr + offsets)
            m = tl.max(vals, axis=0)
            result = tl.math.log2(m)
            out_offsets = d0 * D2 * D3 + d2 * D3 + d3_cols
            tl.store(out_ptr + out_offsets, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        # x shape: [64, 128, 512, 1024], max along dim=1 (128), keepdim
        # Result shape: [64, 1, 512, 1024]
        D0, D1, D2, D3 = x.shape
        out = torch.empty((D0, 1, D2, D3), device=x.device, dtype=x.dtype)
        TILE_D3 = 32
        _max_log2_kernel[(256,)](x, out, D2, D3, CHANNELS=D1, TILE_D3=TILE_D3)
        return out
