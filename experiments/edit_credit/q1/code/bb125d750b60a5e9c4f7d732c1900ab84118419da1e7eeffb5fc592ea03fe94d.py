import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(x_ptr, out_ptr, in_c, in_h, in_w, out_c, out_h, out_w,
                      pl, pr, pt, pb, divisor):
    pid = tl.program_id(0)
    # total output elements
    total = out_c * out_h * out_w
    # elements per program handled in tiles
    TILE = 4096
    # loop over tiles across the whole flattened output
    # use a fixed grid of programs; each program handles a strided set of tiles
    num_prog = tl.num_programs(0)
    tile = pid
    while tile < (total + TILE - 1) // TILE:
        off = tile * TILE + tl.arange(0, TILE)
        # map flat output index to (n, c, h, w)
        # out shape: (N, out_c, out_h, out_w)
        # we assume batch dim N is folded into the flat index; but we need N.
        # Instead compute using 4D indexing.
        # flat index -> n, c, h, w
        n = off // (out_c * out_h * out_w)
        rem = off % (out_c * out_h * out_w)
        c = rem // (out_h * out_w)
        rem2 = rem % (out_h * out_w)
        h = rem2 // out_w
        w = rem2 % out_w
        # map to input coords
        in_h_coord = h - pt
        in_w_coord = w - pl
        valid = (in_h_coord >= 0) & (in_h_coord < in_h) & \
                (in_w_coord >= 0) & (in_w_coord < in_w) & (c < in_c)
        # input flat index: n * in_c * in_h * in_w + c * in_h * in_w + in_h_coord * in_w + in_w_coord
        in_flat = n * (in_c * in_h * in_w) + c * (in_h * in_w) + in_h_coord * in_w + in_w_coord
        val = tl.load(x_ptr + in_flat, mask=valid, other=0.0)
        val = tl.math.round(val / divisor) * divisor
        tl.store(out_ptr + off, val, mask=off < total)
        tile += num_prog


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        pl, pr, pt, pb = self.pad_width
        in_c, in_h, in_w = x.shape[1], x.shape[2], x.shape[3]
        out_c = in_c
        out_h = in_h + pt + pb
        out_w = in_w + pl + pr
        out = torch.empty((x.shape[0], out_c, out_h, out_w), device=x.device, dtype=x.dtype)
        grid = (256,)
        _pad_round_kernel[grid](
            x, out, in_c, in_h, in_w, out_c, out_h, out_w,
            pl, pr, pt, pb, self.rounding_divisor,
        )
        return out
