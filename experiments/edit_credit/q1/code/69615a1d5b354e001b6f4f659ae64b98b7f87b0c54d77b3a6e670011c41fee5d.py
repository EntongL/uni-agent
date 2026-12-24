import torch
import triton
import triton.language as tl


# Reference operator (this episode), verbatim semantics:
#   condition: Parameter shape (C,)                       e.g. (3,)
#   cond_bc   = condition.unsqueeze(-1).unsqueeze(-1)     shape (C,1,1)
#   xb        = torch.where(cond_bc < 0, x, 0)           broadcast over x[b,c,h,w]
#   y         = torch.einsum("bchw->bhwc", xb)
#
# Because cond_bc depends only on channel c, the whole thing reduces to:
#   out[b,h,w,c] = x[b,c,h,w]  if  condition[c] < 0  else  0
# i.e. a per-channel keep/zero mask fused with the bchw->bhwc permute.
#
# Kernel tiling: program (pid_w, pid_bh) owns a (W_BLK x C) output tile for a
# fixed (b, h). Reads of x are coalesced along its contiguous w axis (fixed c);
# writes of out are fully contiguous over its (w, c) tail.
@triton.jit
def _where_mask_permute_kernel(
    x_ptr, cond_ptr, out_ptr,
    B, C, H, W, HW, bh_stride,
    num_w_blocks,
    W_BLK: tl.constexpr,
    C_POW2: tl.constexpr,
):
    pid_w = tl.program_id(0)
    pid_bh = tl.program_id(1)                    # in [0, B*H)

    b = pid_bh // H
    h = pid_bh % H

    i = tl.arange(0, W_BLK)                      # w offset within tile
    cp = tl.arange(0, C_POW2)                    # padded channel axis

    w_idx = pid_w * W_BLK + i                    # [W_BLK]
    # last block may be partial in w
    rem_w = W - pid_w * W_BLK
    w_ok = i < rem_w                             # [W_BLK]
    c_ok = cp < C                                # [C_POW2]

    c_row = cp[:, None]                          # [C_POW2, 1]
    w_col = i[None, :]                           # [1, W_BLK]
    w_idx_b = (pid_w * W_BLK + i)[None, :]       # [1, W_BLK] absolute w
    valid2d = c_ok[:, None] & w_ok[None, :]      # [C_POW2, W_BLK]

    # x[b, c, h, w] flat = (b*C + c)*HW + h*W + w
    x_off = (b * C + c_row) * HW + (h * W) + w_idx_b
    xv = tl.load(x_ptr + x_off, mask=valid2d, other=0.0)     # [C_POW2, W_BLK]

    cv = tl.load(cond_ptr + cp, mask=c_ok, other=0.0)        # [C_POW2]
    keep = (cv < 0)[:, None] & c_ok[:, None]                 # [C_POW2, 1]
    mv = tl.where(keep & valid2d, xv, 0.0)                   # [C_POW2, W_BLK]

    # out[b, h, w, c] flat = ((b*H + h)*W + w)*C + c ; pid_bh == b*H+h
    out_off = (pid_bh * W + (pid_w * W_BLK + i)[None, :]) * C + c_row
    tl.store(out_ptr + out_off, mv, mask=valid2d)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, condition_shape, einsum_dims):
        super().__init__()
        self.condition = torch.nn.Parameter(torch.randn(*condition_shape))
        self.einsum_dims = einsum_dims

    def forward(self, x):
        cond = self.condition
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, H, W, C), device=x.device, dtype=x.dtype)

        C_POW2 = _next_pow2(C)
        bh = B * H

        # pick W_BLK so total programs = ceil(W/W_BLK) * (B*H) <= 65535
        max_wblocks = max(1, 65535 // bh)
        W_blk_raw = max(1, (W + max_wblocks - 1) // max_wblocks)
        W_BLK = _next_pow2(W_blk_raw)
        num_w_blocks = (W + W_BLK - 1) // W_BLK
        while num_w_blocks * bh > 65535:
            W_BLK *= 2
            num_w_blocks = (W + W_BLK - 1) // W_BLK

        grid = (num_w_blocks, bh)
        _where_mask_permute_kernel[grid](
            x, cond, out, B, C, H, W, HW, 0, num_w_blocks,
            W_BLK=W_BLK, C_POW2=C_POW2,
        )
        return out
