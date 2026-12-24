import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(X, IDX, OUT,
                        B, C, H, W, Nf, OH, OW,
                        RB: tl.constexpr, CW: tl.constexpr,
                        TB: tl.constexpr, TW: tl.constexpr):
    # RB = pool block height (Nf // OH), CW = pool block width (W // OW)
    # TB, TW = tile sizes for loading (power of 2, >= RB, CW)
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)

    oh = pid_o // OW
    ow = pid_o - oh * OW

    # Tile indices for the pool block rows and cols
    r_idx = tl.arange(0, TB)  # rows within pool block
    w_idx = tl.arange(0, TW)  # cols within pool block

    # Mask for valid rows/cols in the pool block
    r_mask = r_idx < RB
    w_mask = w_idx < CW

    # Gather: for each (r, w) in the pool block, the source height index is IDX[b,c,oh*RB+r, ow*CW+w]
    # X[b, c, src_h, w_global]
    base_x = X + (pid_b * C + pid_c) * H * W
    base_idx = IDX + (pid_b * C + pid_c) * Nf * W

    # Source row (height) indices: (TB, TW)
    src_h = tl.load(base_idx + (oh * RB + r_idx[:, None]) * W + (ow * CW + w_idx[None, :]),
                    mask=r_mask[:, None] & w_mask[None, :], other=0)

    # X values: (TB, TW)
    vals = tl.load(base_x + src_h * W + (ow * CW + w_idx[None, :]),
                   mask=r_mask[:, None] & w_mask[None, :], other=0.0)

    # Average over the pool block
    acc = tl.sum(vals.to(tl.float32), axis=0)  # sum over rows -> (TW,)
    # Need full 2D sum
    acc = tl.sum(vals.to(tl.float32))

    denom = tl.where(r_mask[:, None] & w_mask[None, :], 1, 0).to(tl.float32)
    denom = tl.sum(denom)

    out_val = (acc / denom).to(OUT.dtype.element_ty)

    out_ptr = OUT + (pid_b * C + pid_c) * OH * OW + oh * OW + ow
    tl.store(out_ptr, out_val)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        B, C, H, W = x.shape
        OH, OW = self.pool_output_size
        Nf = self.num_features

        RB = Nf // OH  # pool block height
        CW = W // OW   # pool block width

        # Tile sizes: next power of 2
        TB = triton.next_power_of_2(RB)
        TW = triton.next_power_of_2(CW)

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        grid = (B, C, OH * OW)
        _gather_pool_kernel[grid](
            x, indices, out,
            B, C, H, W, Nf, OH, OW,
            RB, CW, TB, TW,
        )
        return out
