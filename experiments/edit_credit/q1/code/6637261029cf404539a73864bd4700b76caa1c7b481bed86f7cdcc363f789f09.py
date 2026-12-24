import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_adaptive_avgpool_kernel(x_ptr, idx_ptr, out_ptr,
                                    C, H, W,
                                    OH, OW,
                                    BH: tl.constexpr, BW: tl.constexpr,
                                    H_IN: tl.constexpr):
    # out is (B, C, OH, OW).  Each program owns one output spatial cell (oh, ow)
    # for a whole block of (b, c) planes.  For that cell the gather output value
    # is x[b, c, oh, iw[b,c,oh,ow]] and the pool output is the average over the
    # whole input height H of that gathered column.  All gather indexing and the
    # H/W pool reduction live here in Triton (tl.load / tl.store).
    bh = tl.program_id(0)
    ow = tl.program_id(1)
    oh = tl.program_id(2)

    bh_offs = tl.arange(0, BH)
    c_offs = tl.arange(0, BW)
    h_offs = tl.arange(0, H_IN)

    # plane p (row-major over (b, c)):  b = p // C,  c = p % C
    p = bh * BH + bh_offs
    c = p % C

    # per-plane row-start offsets
    #   x[b, c, oh, 0]          :  p * H * W + oh * W
    #   idx[b, c, oh, 0]        :  p * W            (indices has one row per (b,c,oh))
    x_base = p * H * W + oh * W
    idx_base = p * W

    # per-(plane, output-cell) column index (gather index):  iw[b, c, oh, ow]
    col = tl.load(idx_ptr + idx_base[:, None] + ow)            # (BH,)
    # gathered column address per (plane, height-row h):  x[b, c, h, col]
    colb = x_base[:, None] + (col[:, None] + h_offs[None, :]) * W  # (BH, H_IN)

    vals = tl.load(x_ptr + colb)                              # (BH, H_IN)
    sums = tl.sum(vals, axis=1)                               # (BH,)
    means = sums / H                                          # (BH,)

    # out[b, c, oh, ow]
    out_addr = p * OH * OW + oh * OW + ow                     # (BH,)
    out2d = out_addr[:, None] + c_offs[None, :]               # (BH, BW)
    vals2d = means[:, None] + tl.zeros((BH, BW), dtype=x_ptr.dtype.element_ty)
    tl.store(out_ptr + out2d, vals2d)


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

        BH = 8
        BW = triton.next_power_of_2(max(C, 1))
        H_IN = triton.next_power_of_2(max(H, 1))

        grid = (triton.cdiv(B * C, BH), OW, OH)
        _gather_adaptive_avgpool_kernel[grid](
            x, indices, out,
            C, H, W,
            OH, OW,
            BH=BH, BW=BW, H_IN=H_IN,
        )
        return out
