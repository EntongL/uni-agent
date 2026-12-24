import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     BLOCK_OUT: tl.constexpr, BLOCK_C: tl.constexpr):
    # x shape: [64, 128, 512, 1024], contiguous
    # out shape: [64, 1, 512, 1024], contiguous
    # out flat index i: b=i//(512*1024), d2=(i//1024)%512, d3=i%1024
    # x[b,c,d2,d3] flat = b*(128*512*1024) + c*(512*1024) + d2*1024 + d3
    #
    # Grid: 256 programs. Each program processes a chunk of output elements.
    # For each output element, reduce over c in [0,128).
    #
    # Strategy: process BLOCK_OUT output elements at a time.
    # For each, load x values along c dimension in chunks of BLOCK_C.
    # Keep it 1D: for a fixed (b,d2,d3), x values along c are strided by 512*1024.
    #
    # Simpler: each program handles one d3 slice for a given (b,d2).
    # Actually let's just do: grid=256, each program loops over output tiles.
    # For each tile of BLOCK_OUT consecutive output elements (same b,d2 if BLOCK_OUT<=1024):
    #   they share b and d2, vary in d3
    #   load x[b, :, d2, d3_range] which is [128, BLOCK_OUT] but strided

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # Total output: 64*512*1024 = 33554432
    # Each program handles strided tiles
    TOTAL = 64 * 512 * 1024
    TILE = BLOCK_OUT  # consecutive output elements per tile

    for tile_idx in range(pid, TOTAL // TILE, num_progs):
        out_start = tile_idx * TILE
        # out_start maps to: b = out_start // (512*1024), rem = out_start % (512*1024)
        # d2 = rem // 1024, d3_start = rem % 1024
        # Since TILE=64 and 1024%64==0, d3_start is always multiple of 64
        # so all BLOCK_OUT elements share same b, d2
        b = out_start // (512 * 1024)
        rem = out_start % (512 * 1024)
        d2 = rem // 1024
        d3_start = rem % 1024

        # x base for [b, 0, d2, d3_start] = b*(128*512*1024) + 0 + d2*1024 + d3_start
        x_base = b * (128 * 512 * 1024) + d2 * 1024 + d3_start
        # x[b, c, d2, d3_start + i] = x_base + c * (512*1024) + i
        # Load [BLOCK_C, BLOCK_OUT] tile
        m = tl.full([BLOCK_OUT], float('-inf'), dtype=tl.float32)
        for c_off in range(0, 128, BLOCK_C):
            c_idx = c_off + tl.arange(0, BLOCK_C)
            # [BLOCK_C, BLOCK_OUT]
            vals = tl.load(x_ptr + x_base + c_idx[:, None] * (512 * 1024) + tl.arange(0, BLOCK_OUT)[None, :])
            m = tl.maximum(m, tl.max(vals, axis=0))
        result = tl.log2(m)
        tl.store(out_ptr + out_start + tl.arange(0, BLOCK_OUT), result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        dim0, dim1, dim2, dim3 = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((dim0, 1, dim2, dim3), dtype=x.dtype, device=x.device)
        BLOCK_OUT = 64
        BLOCK_C = 16
        grid = (256,)
        _max_log2_kernel[grid](
            x, out,
            BLOCK_OUT=BLOCK_OUT, BLOCK_C=BLOCK_C,
            num_warps=2,
        )
        return out
