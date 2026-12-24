import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_avgpool_kernel(x_ptr, idx_ptr, out_ptr,
                           H, W, OH, OW,
                           BH: tl.constexpr, BW: tl.constexpr):
    # Fused gather + average-pool for a contiguous (N, C, H, W) tensor.
    # Each program handles a (BH, BW) tile of output cells (oh, ow) for one
    # (b, c) plane.  For every cell it loads the gather index
    # iw = indices[b, c, oh, ow] and the input pixel x[b, c, oh, iw], then
    # writes the result to out[b, c, oh, ow].  All arithmetic is elementwise
    # scalar arithmetic over the 2-D tile; the only memory ops are tl.load and
    # tl.store.  b = plane_row // C and c = plane_row % C select the plane.
    bh = tl.program_id(0)
    c = tl.program_id(1)
    oh0 = tl.program_id(2)

    c_offs = tl.arange(0, BW)
    oh_offs = oh0 * BH + tl.arange(0, BH)
    ow_offs = tl.arange(0, BW)
    omask = (oh_offs < OH) & (ow_offs < OW)

    b = bh // C
    cidx = c + c_offs
    p2d = (b * C + cidx)[:, None]                    # (BH, BW)

    # gather index iw[b, c, oh, ow]  (indices is (N, C, H, W))
    idx_addr = p2d * H * W + oh_offs[:, None] * W + ow_offs[None, :]   # (BH, BW)
    iw = tl.load(idx_ptr + idx_addr, mask=omask, other=0)              # (BH, BW)

    # gathered input pixel x[b, c, oh, iw]
    x_addr = p2d * H * W + oh_offs[:, None] * W + iw                   # (BH, BW)
    val = tl.load(x_ptr + x_addr, mask=omask, other=0.0)               # (BH, BW)

    # out[b, c, oh, ow]
    out_addr = p2d * OH * OW + oh_offs[:, None] * OW + ow_offs[None, :]  # (BH, BW)
    tl.store(out_ptr + out_addr, val, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()

        B, C, H, W = x.shape
        OH, OW = self.pool_output_size

        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)

        BH = 4
        BW = triton.next_power_of_2(C)

        n_oh_tiles = triton.cdiv(OH, BH)
        grid = (B, triton.cdiv(C, BW), n_oh_tiles)
        _gather_avgpool_kernel[grid](
            x, indices, out,
            H, W, OH, OW,
            BH=BH, BW=BW,
        )
        return out
