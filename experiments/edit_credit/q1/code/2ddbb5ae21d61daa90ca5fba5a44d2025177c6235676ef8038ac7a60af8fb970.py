import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_avgpool_kernel(x_ptr, idx_ptr, out_ptr,
                           C, H, W,
                           N, OH, OW,
                           HW,
                           NH: tl.constexpr,
                           NW: tl.constexpr,
                           BH: tl.constexpr, BW: tl.constexpr):
    # Fused gather + adaptive average-pool for a contiguous (B, C, H, W) tensor.
    #
    # Semantics reproduced from the reference:
    #   gathered[b, c, k, w] = x[b, c, indices[b, c, k, w], w]   (gather dim = 2)
    #     -> gathered shape (B, C, N, W)   (dim-2 size becomes N)
    #   out[b, c, oh, ow] = mean over gathered[b, c, NH*oh : NH*(oh+1),
    #                                          NW*ow : NW*(ow+1)]
    #     where NH = N / OH, NW = W / OW  (pool input height is N, not H)
    #
    # Each program computes ONE output cell (oh, ow) for ONE (b, c) plane by
    # reducing the BH x BW tile of (k, wcol) that maps into that cell:
    #   k    = oh * NH + h       h in [0, NH)      (k indexes gathered dim, [0,N))
    #   wcol = ow * NW + w       w in [0, NW)      (wcol indexes width, [0,W))
    #
    # Memory ops are only tl.load / tl.store; everything else is scalar
    # address arithmetic.  b = plane // C, c = plane % C select the plane.
    plane = tl.program_id(0)      # b*C + c
    oh = tl.program_id(1)
    ow = tl.program_id(2)

    h = tl.arange(0, BH)
    w = tl.arange(0, BW)
    hm = h < NH                                       # (BH,)
    wm = w < NW                                       # (BW,)
    om = hm[:, None] & wm[None, :]                    # (BH, BW)

    k = oh * NH + h                                   # (BH,)   gathered-row index
    wcol = ow * NW + w                                # (BW,)   width index

    kh = k[:, None]                                   # (BH, 1)
    wc = wcol[None, :]                                # (1, BW)

    # gather index idx[b, c, k, wcol]  layout (B, C, N, W)
    # addr = ((b*C + c)*N + k) * W + wcol
    idx_addr = (plane * N + kh) * W + wc              # (BH, BW)
    iw = tl.load(idx_ptr + idx_addr, mask=om, other=0)         # (BH, BW) int64

    # gathered pixel x[b, c, iw, wcol]  addr = (b*C + c)*H*W + iw*W + wcol
    x_addr = plane * HW + iw * W + wc                 # (BH, BW)
    val = tl.load(x_ptr + x_addr, mask=om, other=0.0)          # (BH, BW)

    s = tl.sum(val)
    cnt = tl.sum(om.to(val.dtype))

    # out[b, c, oh, ow]  layout (B, C, OH, OW)
    out_addr = ((plane * OH + oh) * OW + ow)
    tl.store(out_ptr + out_addr, s / cnt)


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
        N = indices.shape[2]        # gathered dim-2 size == pool input height

        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)

        HW = H * W
        NH = N // OH                # gathered rows per output cell (N/OH)
        NW = W // OW                # width cols per output cell (W/OW)
        BH = triton.next_power_of_2(NH)
        BW = triton.next_power_of_2(NW)

        grid = (B * C, OH, OW)
        _gather_avgpool_kernel[grid](
            x, indices, out,
            C, H, W,
            N, OH, OW,
            HW,
            NH=NH, NW=NW,
            BH=BH, BW=BW,
        )
        return out
