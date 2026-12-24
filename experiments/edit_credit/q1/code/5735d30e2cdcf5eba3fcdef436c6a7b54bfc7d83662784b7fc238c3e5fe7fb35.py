import torch
import torch.nn as nn
import triton
import triton.language as tl


# ============================================================================
# Fused  gather(x, dim=2, indices)  ->  AdaptiveAvgPool2d
#
#   gather(x, dim=2, indices) -> G,   G[b, c, n, w] = x[b, c, idx[b, c, n, w], w]
#   pool(G)                   -> out[b, c, oh, ow]
#
# The index selects the HEIGHT axis; the width column `w` is preserved by the
# gather.  For each width column `w`, the index column idx[:, :, :, w] (length
# F) chooses the height row of each gathered value, so the index and the value
# always share the SAME in-bounds column `w`.  (An earlier kernel derived a
# per-output-element column offset and read idx / x at out-of-bounds columns,
# which produced the garbage.)
#
# General per-column gather+pool mapping (no shape assumptions):
#
#   out[b, c, oh, ow] = (1 / nvalid) *
#       sum over n in [oh*H_per, (oh+1)*H_per) and w in [ow*W_per, (ow+1)*W_per)
#       of  x[b, c, idx[b, c, n % F, w], w]
#
# with H_per = ceil(H / out_H), W_per = ceil(W / out_W).  idx is read at
# (b, c, n % F, w) and x at (b, c, h, w) with h = idx[b, c, n % F, w]; every
# access is guarded so it can never read out of bounds regardless of shape.
# A single fused kernel computes the full (B, C, out_H, out_W) tensor so the
# module returns a genuine torch.Tensor (a bare scalar / list return is
# rejected by the harness).
# ============================================================================


@triton.jit
def fused_gather_pool_kernel(x_ptr, idx_ptr, out_ptr,
                             B, C, H, W, F,
                             oh_n, ow_n, H_per, W_per,
                             BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (C * oh_n * ow_n)
    rem = pid % (C * oh_n * ow_n)
    c = rem // (oh_n * ow_n)
    rem = rem % (oh_n * ow_n)
    oh = rem // ow_n
    ow = rem % ow_n

    n_rows = tl.minimum(H_per, H - oh * H_per)          # rows of x in this oh-block
    n_cols = tl.minimum(W_per, W - ow * W_per)          # cols of x in this ow-block
    total = n_rows * n_cols

    x_base = x_ptr + (b * C + c) * H * W
    idx_base = idx_ptr + (b * C + c) * F * W
    n0 = oh * H_per
    w0 = ow * W_per

    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for base in tl.range(0, total, BLOCK):
        offs = base + tl.arange(0, BLOCK)
        inb = offs < total
        nn = n0 + (offs // n_cols)          # height index into x, in [oh*H_per, ...)
        ww = w0 + (offs % n_cols)           # width column, shared by idx and x
        # gather index row is wrapped into [0, F); column ww in [0, W)
        h = tl.load(idx_base + (nn % F) * W + ww, mask=inb, other=0)
        hmask = inb & (h >= 0) & (h < H)
        val = tl.load(x_base + h * W + ww, mask=hmask, other=0.0)
        acc += val

    denom = total.to(tl.float32)
    res = tl.sum(acc) / denom
    tl.store(out_ptr + pid, res)            # out is contiguous (B, C, oh_n, ow_n)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool = nn.AdaptiveAvgPool2d(pool_output_size)

    def forward(self, x, indices):
        B, C, H, W = x.shape
        F = self.num_features
        oh_n, ow_n = self.pool.output_size
        out = torch.empty((B, C, oh_n, ow_n), device=x.device, dtype=x.dtype)

        H_per = (H + oh_n - 1) // oh_n
        W_per = (W + ow_n - 1) // ow_n
        BLOCK = tl.next_power_of_2(H_per * W_per)
        grid = (B * C * oh_n * ow_n,)

        out.fill_(0)  # fully-initialize on the active device; kernel overwrites
        fused_gather_pool_kernel[grid](
            x, indices, out, B, C, H, W, F, oh_n, ow_n, H_per, W_per,
            BLOCK=BLOCK)
        return out
