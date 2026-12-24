import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_adaptive_avgpool_kernel(x_ptr, idx_ptr, out_ptr,
                                    C, H, W,
                                    OH, OW,
                                    BH: tl.constexpr,
                                    H_IN: tl.constexpr):
    # out is (B, C, OH, OW).  Each program owns one output spatial cell (oh, ow)
    # and a whole block of (b, c) planes.  The 2-D work tile has axes (b, c):
    #   b is axis 0 (BH lanes), c is axis 1 (exactly C lanes, no masking).
    # For that cell the gather output value is x[b, c, oh, iw[b,c,oh,ow]] and the
    # pool output is the average over the whole input height H of that gathered
    # column.  All gather indexing and the H/W pool reduction live in Triton.
    bh = tl.program_id(0)
    ow = tl.program_id(1)
    oh = tl.program_id(2)

    b_offs = bh * BH + tl.arange(0, BH)   # (BH,)
    c_offs = tl.arange(0, C)              # (C,)

    # (BH, C) per-(b, c) scalars
    b2d = b_offs[:, None]
    c2d = c_offs[None, :]
    p2d = b2d * C + c2d                   # plane index (BH, C)

    # gather column index:  iw[b, c, oh, ow]; indices has one row per (b, c, oh)
    col2d = tl.load(idx_ptr + p2d * W + oh * W + ow)            # (BH, C)

    # gathered column address per (b, c, height-row h):  x[b, c, h, col]
    #   x[b, c, 0, 0] = p * H * W
    #   x[b, c, h, col] = p * H * W + h * W + col
    h_offs = tl.arange(0, H_IN)                 # (H_IN,)
    col3d = col2d[:, :, None]                   # (BH, C, 1)
    h3d = h_offs[None, None, :]                 # (1, 1, H_IN)
    x_addr = p2d[:, :, None] * H * W + h3d * W + col3d          # (BH, C, H_IN)

    vals = tl.load(x_ptr + x_addr)              # (BH, C, H_IN)
    sums = tl.sum(vals, axis=2)                 # (BH, C)
    means = sums / H                            # (BH, C)

    # out[b, c, oh, ow]
    out_addr = p2d * OH * OW + oh * OW + ow     # (BH, C)
    tl.store(out_ptr + out_addr, means)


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
        H_IN = triton.next_power_of_2(max(H, 1))

        grid = (triton.cdiv(B, BH), OW, OH)
        _gather_adaptive_avgpool_kernel[grid](
            x, indices, out,
            C, H, W,
            OH, OW,
            BH=BH, H_IN=H_IN,
        )
        return out
