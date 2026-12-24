import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr, N, BLOCK_OUT: tl.constexpr, BLOCK_N: tl.constexpr):
    # x shape: (64, N, 512, 1024), out shape: (64, 1, 512, 1024)
    # For each i (0..63), compute max over j (0..N-1) of x[i,j,:,:]
    # 2D tile: (BLOCK_OUT output elements along k*l axis, BLOCK_N along j axis)
    # x offset for (i, j, p) where p = k*1024+l: i*N*524288 + j*524288 + p
    #   = (i*N + j) * 524288 + p
    # For fixed i, tile of (BLOCK_OUT, BLOCK_N):
    #   x[(i*N + j_start + jj) * 524288 + p_start + pp]
    #   = i*N*524288 + (j_start + jj)*524288 + p_start + pp
    #   = (i*N*524288 + p_start) + jj*524288 + pp
    #   => offset = base + jj*524288 + pp  where base = i*N*524288 + p_start
    #   => 2D tile: rows=jj (BLOCK_N), cols=pp (BLOCK_OUT)
    #   => x_ptr[base + jj*524288 + pp] for jj in [0,BLOCK_N), pp in [0,BLOCK_OUT)
    #   => tl.load(x_ptr + base + tl.arange(0,BLOCK_N)[:,None]*524288 + tl.arange(0,BLOCK_OUT)[None,:])
    #   => reduce along axis 0 (jj) to get max for each pp
    #   => store to out[i, 0, p_start + pp] = out_ptr[i*524288 + p_start + pp]

    S23 = 524288  # 512 * 1024
    num_progs = tl.num_programs(0)
    prog_id = tl.program_id(0)

    # Total output elements: 64 * 524288 = 33554432
    # Each program handles chunks of BLOCK_OUT elements, striding by num_progs * BLOCK_OUT
    # But we also need to handle the i dimension (64 values)
    # Total work units: 64 * (524288 / BLOCK_OUT) tiles
    # Let's flatten: total_tiles = 64 * 524288 // BLOCK_OUT
    # Each program handles tiles: prog_id, prog_id + num_progs, prog_id + 2*num_progs, ...

    total_tiles = 64 * (S23 // BLOCK_OUT)
    for tile_idx in range(prog_id, total_tiles, num_progs):
        i = tile_idx // (S23 // BLOCK_OUT)
        p_tile = tile_idx % (S23 // BLOCK_OUT)
        p_start = p_tile * BLOCK_OUT

        base = i * N * S23 + p_start
        jj = tl.arange(0, BLOCK_N)
        pp = tl.arange(0, BLOCK_OUT)
        # Load (BLOCK_N, BLOCK_OUT) tile
        tile = tl.load(x_ptr + base + jj[:, None] * S23 + pp[None, :])
        # Reduce along axis 0 (jj dimension) to get max for each pp
        result = tl.sigmoid(tl.max(tile, axis=0))
        # Store to out[i, 0, p_start + pp]
        tl.store(out_ptr + i * S23 + p_start + pp, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        N = orig_shape[1]  # 128
        out = torch.empty((orig_shape[0], 1, orig_shape[2], orig_shape[3]),
                          dtype=x.dtype, device=x.device)

        BLOCK_OUT = 1024
        BLOCK_N = 128

        grid = (256,)

        _max_sigmoid_kernel[grid](
            x, out, N,
            BLOCK_OUT=BLOCK_OUT,
            BLOCK_N=BLOCK_N,
            num_warps=8,
        )

        return out
