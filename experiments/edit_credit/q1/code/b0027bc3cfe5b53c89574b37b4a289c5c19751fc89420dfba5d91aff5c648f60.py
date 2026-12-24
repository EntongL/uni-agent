import torch
import triton
import triton.language as tl


# Fuse max_pool2d(kernel=2, stride=2) then avg_pool2d(kernel=2, stride=2).
# Input x: (N, C, H, W). Output: (N, C, H/4, W/4).
# For each output cell (i, j), the 4x4 input block [4i:4i+4, 4j:4j+4] is
# split into four 2x2 quadrants; each quadrant's max is taken, then the four
# maxima are averaged.


@triton.jit
def _maxavg_pool_kernel(x_ptr, out_ptr,
                         n, c, h, w,
                         BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # Each program handles one (n, c) plane and a tile of the output grid.
    # Output spatial size is (h//4, w//4).
    pid = tl.program_id(0)
    # Number of output columns per plane
    out_w = w // 4
    # plane index and tile index within plane
    plane = pid // 1  # we launch one program per (n,c,out_row_block)
    # Actually launch grid = n * c * (out_h_blocks) ; each program does a row block
    # Simpler: one program per (n, c), loop over output rows/cols in blocks.
    nc = pid
    nn = nc // c
    cc = nc % c

    base = x_ptr + (nn * c + cc) * h * w
    out_base = out_ptr + (nn * c + cc) * (h // 4) * (w // 4)

    out_h = h // 4
    out_w = w // 4

    for oi in range(0, out_h, BLOCK_H):
        for oj in range(0, out_w, BLOCK_W):
            # output indices
            oi_idx = oi + tl.arange(0, BLOCK_H)
            oj_idx = oj + tl.arange(0, BLOCK_W)
            # input 4x4 block top-left at (4*oi, 4*oj)
            # load the 4x4 region: rows 4*oi .. 4*oi+3, cols 4*oj .. 4*oj+3
            # We need per-quadrant max of 2x2.
            # Build input row/col offsets for the 4x4 block
            # For each output pixel (oi_idx, oj_idx), the 4x4 input block is:
            #   rows: 4*oi_idx + [0,1,2,3]
            #   cols: 4*oj_idx + [0,1,2,3]
            # Quadrant maxima:
            #   q00 = max(x[4r+0,4c+0], x[4r+0,4c+1], x[4r+1,4c+0], x[4r+1,4c+1])
            #   q01 = max(x[4r+0,4c+2], x[4r+0,4c+3], x[4r+1,4c+2], x[4r+1,4c+3])
            #   q10 = max(x[4r+2,4c+0], x[4r+2,4c+1], x[4r+3,4c+0], x[4r+3,4c+1])
            #   q11 = max(x[4r+2,4c+2], x[4r+2,4c+3], x[4r+3,4c+2], x[4r+3,4c+3])
            # result = (q00+q01+q10+q11)/4

            r0 = 4 * oi_idx  # shape (BLOCK_H,)
            c0 = 4 * oj_idx  # shape (BLOCK_W,)

            # Load 4 rows x 4 cols for each output pixel -> do it via 2D loads
            # rows offset: [0,1,2,3], cols offset: [0,1,2,3]
            # x block: base + (r0[:,None] + row_off) * w + (c0[None,:] + col_off)
            row_off = tl.arange(0, 4)  # (4,)
            col_off = tl.arange(0, 4)  # (4,)

            # Full 4x4 block per output pixel: (BLOCK_H, 4, BLOCK_W, 4)
            # Load as (BLOCK_H, 4, BLOCK_W, 4)
            # addr = base + (r0[:,None,None] + row_off[None,:,None]) * w + (c0[None,None,:] + col_off[None,:])
            addr = (base +
                    (r0[:, None, None] + row_off[None, :, None]) * w +
                    (c0[None, None, :] + col_off[None, :, None]))
            # shape: (BLOCK_H, 4, BLOCK_W, 4)
            vals = tl.load(addr)

            # quadrant maxes
            # q00: rows 0-1, cols 0-1
            q00 = tl.max(tl.max(vals[:, 0:2, :, 0:2], axis=1), axis=3)
            # q01: rows 0-1, cols 2-3
            q01 = tl.max(tl.max(vals[:, 0:2, :, 2:4], axis=1), axis=3)
            # q10: rows 2-3, cols 0-1
            q10 = tl.max(tl.max(vals[:, 2:4, :, 0:2], axis=1), axis=3)
            # q11: rows 2-3, cols 2-3
            q11 = tl.max(tl.max(vals[:, 2:4, :, 2:4], axis=1), axis=3)

            result = (q00 + q01 + q10 + q11) / 4.0

            # store
            out_addr = out_base + oi_idx[:, None] * out_w + oj_idx[None, :]
            tl.store(out_addr, result)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        out = torch.empty((n, c, h // 4, w // 4), device=x.device, dtype=x.dtype)
        # one program per (n, c) plane
        grid = (n * c,)
        _maxavg_pool_kernel[grid](
            x, out, n, c, h, w,
            BLOCK_H=1, BLOCK_W=8,
        )
        return out
