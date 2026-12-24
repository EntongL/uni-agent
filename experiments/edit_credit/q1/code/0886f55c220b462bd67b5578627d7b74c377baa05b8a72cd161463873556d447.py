import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(x_ptr, out_ptr, N, repeat,
                                   BLOCK_N: tl.constexpr):
    # torch.sort(x, dim=0) sorts each column independently (stable, ascending),
    # then repeat_interleave repeats each sorted row `repeat` times along dim 0.
    # N == BLOCK_N (64), repeat == 32.  Each program handles one column c.
    #
    # The sort is a full bitonic sorting network implemented with reshape +
    # vector min/max only (constant local footprint, fully unrolled, no NxN
    # matrix, no multi-buffered sequential loop).  The repeat is a broadcast +
    # reshape.  This stays within the BiSheng uniform buffer.
    c = tl.program_id(0)

    p = tl.arange(0, BLOCK_N)
    v = tl.load(x_ptr + p * N + c)

    # ---- Bitonic sort (ascending) for BLOCK_N == 64 ----
    # Standard iterative bitonic network:
    #   for k in 1..6:                     # block size = 2^k
    #     for j in (k-1) .. 0:             # compare distance = 2^j
    #       compare-exchange elements 2^j apart, direction alternating per
    #       super-block of size 2^(k+1): first half ascending, second descending.
    #
    # We express each compare-exchange by reshaping v into tiles of size
    # 2^(j+1) and comparing the two halves with the correct direction.
    #
    # Direction for a tile starting at index t (tile size = 2*dist = 2^(j+1)):
    #   The tile belongs to a super-block of size 2^(k+1).  Within that
    #   super-block, tiles in the first half sort ascending, second half
    #   descending.  Equivalently, direction = ascending iff
    #   (t // (2^(k+1))) % 2 == 0.

    for k in tl.static_range(1, 7):
        for j in tl.static_range(k - 1, -1, -1):
            dist = 1 << j                  # compare distance
            tile = 1 << (j + 1)            # tile size = 2 * dist
            super_block = 1 << (k + 1)     # direction period
            # Reshape v into [BLOCK_N // tile, tile].
            v2 = v.reshape(BLOCK_N // tile, tile)
            # Split each tile into two halves of size `dist`.
            v3 = v2.reshape(BLOCK_N // tile, 2, dist)
            half0 = v3[:, 0, :]            # first half  (positions [0, dist))
            half1 = v3[:, 1, :]            # second half (positions [dist, tile))
            # Direction: ascending for tiles in the first half of each super-block.
            # tile index within super-block: (row % (super_block // tile))
            # ascending if that index < (super_block // (2 * tile))
            row = tl.arange(0, BLOCK_N // tile)
            tiles_per_super = super_block // tile
            half_super = super_block // (2 * tile)
            asc = (row % tiles_per_super) < half_super
            # element-wise merge of the two halves
            lo = tl.minimum(half0, half1)
            hi = tl.maximum(half0, half1)
            # ascending tile: first half gets lo, second gets hi
            # descending tile: first half gets hi, second gets lo
            first = tl.where(asc[:, None], lo, hi)
            second = tl.where(asc[:, None], hi, lo)
            merged = tl.join(first, second)  # [BLOCK_N//tile, 2, dist]
            v = merged.reshape(BLOCK_N)

    # ---- repeat_interleave along dim 0 ----
    # out row i = sorted_vals[i // repeat].  total rows = BLOCK_N * repeat.
    out_vec = v.reshape(BLOCK_N, 1).broadcast_to(BLOCK_N, repeat).reshape(BLOCK_N * repeat)
    o = tl.arange(0, BLOCK_N * repeat)
    tl.store(out_ptr + o * N + c, out_vec)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        repeat = self.repeat_interleave_dimensions
        out = torch.empty((N * repeat, x.shape[1]), dtype=x.dtype, device=x.device)

        grid = (x.shape[1],)
        _sort_repeat_interleave_kernel[grid](
            x, out, N, repeat,
            BLOCK_N=N,
            num_warps=1,
        )
        return out
