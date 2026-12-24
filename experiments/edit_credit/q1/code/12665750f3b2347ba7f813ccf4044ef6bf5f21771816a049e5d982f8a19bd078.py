import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (faithful semantics):
#   x : [N, C, H, W]
#   x = torch.mean(x, dim=1, keepdim=True)   -> [N, 1, H, W]   (mean over C)
#   x = F.softmax(x, dim=1)                  -> [N, 1, H, W]   (softmax over size-1 dim)
#
# Both stages are computed in Triton.  For every (n, h, w) we reduce the channel
# axis dim=1 by averaging (stage A) to a single reduced scalar m, then evaluate
# the softmax expression over dim=1 of the keepdim-mean tensor [N,1,H,W] (stage
# B).  dim=1 has size 1, so the softmax row is the single element m and the
# numerically-stable form exp(m - max) / sum(exp(m - max)) is carried through
# from the reduced value loaded from memory.


@triton.jit
def _mean_softmax_dim1_kernel(
    Xp, Op,
    N, Ci, Cf, H, W,
    sxn, sxc, sxh, sxw,
    son, soh, sow,
    C_TILE: tl.constexpr,
    POS_TILE: tl.constexpr,
):
    pid = tl.program_id(0)

    pos_start = pid * POS_TILE
    offs_pos = pos_start + tl.arange(0, POS_TILE)
    mask_pos = offs_pos < (N * H * W)

    # decode (n, h, w) from flattened position; W innermost, then H, then N.
    w = offs_pos % W
    hw = offs_pos // W
    h = hw % H
    n = hw // H

    # channel tile (C is small; here C == 1). Pad to C_TILE with masking.
    offs_c = tl.arange(0, C_TILE)
    mask_c = offs_c < Ci

    # x[n, c, h, w] index = n*sxn + c*sxc + h*sxh + w*sxw
    base = n * sxn + h * sxh + w * sxw                    # [POS_TILE]
    ptr = base[:, None] + offs_c[None, :] * sxc           # [POS_TILE, C_TILE]
    load_mask = mask_pos[:, None] & mask_c[None, :]

    x = tl.load(Xp + ptr, mask=load_mask, other=0.0)
    csum = tl.sum(x, axis=1)                              # [POS_TILE]
    m = csum / Cf                                         # stage A: mean over dim=1

    # stage B: softmax over dim=1 of the keepdim-mean tensor [N,1,H,W].
    # row along dim=1 is the single element m; numerically-stable softmax of it.
    mx = tl.maximum(m, m)
    e = tl.exp(m - mx)
    denom = e
    out_val = e / denom

    # store to op[n, 0, h, w]  (out dim=1 is size 1, its stride unused)
    obase = n * son + h * soh + w * sow                   # [POS_TILE]
    tl.store(Op + obase, out_val, mask=mask_pos)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, 1, H, W), device=x.device, dtype=x.dtype)

        sxn = x.stride(0)
        sxc = x.stride(1)
        sxh = x.stride(2)
        sxw = x.stride(3)
        son = out.stride(0)
        soh = out.stride(2)
        sow = out.stride(3)

        C_TILE = triton.next_power_of_2(C)
        total_pos = N * H * W

        POS_TILE = 512
        grid = (triton.cdiv(total_pos, POS_TILE),)

        _mean_softmax_dim1_kernel[grid](
            x, out,
            N, C, float(C), H, W,
            sxn, sxc, sxh, sxw,
            son, soh, sow,
            C_TILE=C_TILE,
            POS_TILE=POS_TILE,
        )
        return out
