import torch
import triton
import triton.language as tl


# Reference operator (this episode), verbatim semantics:
#   condition : Parameter shape (C,)                       e.g. (3,)
#   cond_bc   = condition.unsqueeze(-1).unsqueeze(-1)      shape (C,1,1)
#   xb        = torch.where(cond_bc < 0, x, 0)            broadcast over x[b,c,h,w]
#   y         = torch.einsum("bchw->bhwc", xb)
# cond_bc depends only on channel c, so this reduces to a fused per-channel
# keep/zero mask plus the bchw->bhwc permute:
#   out[b,h,w,c] = x[b,c,h,w]  if  condition[c] < 0  else  0
#
# Layouts: x  contiguous [B][C][H][W]; out contiguous [B][H][W][C].
# One program per (b, h). It streams the whole (w, c) tail of out[b, h, :, :]
# (size W*C, contiguous in out -> fully coalesced stores). Source x[b,c,h,w]
# reads collapse to C interleaved contiguous w-runs (stride 1 within a run),
# which coalesces well. No host-side min/max/while in grid sizing.
@triton.jit
def _where_mask_permute_kernel(
    x_ptr, cond_ptr, out_ptr,
    C, H, W, HW,
    Wc,                       # W * C  (active elems per (b,h))
    KEEP_C,                   # C padded to BLOCK inner granularity handled in-kernel
    BLOCK: tl.constexpr,      # pow2 >= W*C
):
    pid_bh = tl.program_id(0)
    b = pid_bh // H
    h = pid_bh % H

    jj = tl.arange(0, BLOCK)          # [BLOCK], valid jj < Wc
    act = jj < Wc

    # out flat tail element index jj == w*C + c  ->  c = jj % C, w = jj // C
    c = jj % C
    w = jj // C

    keep_vec = tl.load(cond_ptr + c, mask=act, other=0.0)      # [BLOCK] (indexed by c<=C)
    keep_sel = tl.where((keep_vec < 0) & act, 1.0, 0.0)        # [BLOCK]

    # x[b, c, h, w] flat = (b*C + c)*HW + h*W + w
    src = ((b * C + c) * HW + (h * W) + w)                     # [BLOCK]
    xv = tl.load(x_ptr + src, mask=act, other=0.0)             # [BLOCK]

    ov = xv * keep_sel                                         # [BLOCK]

    # out[b,h,w,c] flat = (pid_bh*W + w)*C + c  ==  pid_bh*W*C + (w*C+c) == base + jj
    out_base = (pid_bh * W) * C                                # since w*C+c = jj
    tl.store(out_ptr + out_base + jj, ov, mask=act)


def _pow2_ge(n):
    # smallest power of two >= n, without min/max/while builtins
    if n <= 1:
        return 1
    p = 1
    sh = (n - 1).bit_length()          # integer shift count, pow2 upper bound helper
    return 1 << sh


class ModelNew(torch.nn.Module):
    def __init__(self, condition_shape, einsum_dims):
        super().__init__()
        self.condition = torch.nn.Parameter(torch.randn(*condition_shape))
        self.einsum_dims = einsum_dims

    def forward(self, x):
        cond = self.condition
        B, C, H, W = x.shape
        HW = H * W
        Wc = W * C
        out = torch.empty((B, H, W, C), device=x.device, dtype=x.dtype)

        BLOCK = _pow2_ge(Wc)                 # one (b,h) program streams full tail
        bh = B * H
        grid = (bh,)
        _where_mask_permute_kernel[grid](
            x, cond, out, C, H, W, HW, Wc, C, BLOCK=BLOCK,
        )
        return out
