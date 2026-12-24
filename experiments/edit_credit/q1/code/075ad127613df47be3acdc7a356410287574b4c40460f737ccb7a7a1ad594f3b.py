import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_pad_kernel(X, OUT, padding_value,
                    C, H, W, OH, OW,
                    BLOCK_SIZE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow_blk = tl.program_id(3)

    ow_start = pid_ow_blk * BLOCK_SIZE
    offs_ow = ow_start + tl.arange(0, BLOCK_SIZE)

    oh = pid_oh
    oc_base = pid_n * C * OH * OW + pid_c * OH * OW + oh * OW

    # source coordinates: oh-1, ow-1
    sh = oh - 1
    sw = offs_ow - 1

    # valid interior mask
    sh_ok = (sh >= 0) & (sh < H)
    sw_ok = (sw >= 0) & (sw < W)
    ow_ok = offs_ow < OW

    interior_ok = sh_ok & sw_ok & ow_ok

    # compute source pointer offset for interior elements
    # x[n, c, sh, sw]
    src_off = pid_n * C * H * W + pid_c * H * W + sh * W + sw
    src_mask = interior_ok
    val = tl.load(X + src_off, mask=src_mask, other=0.0)
    val = tl.exp(val)

    pad_val = tl.full((BLOCK_SIZE,), padding_value, dtype=X.dtype.element_ty)
    result = tl.where(interior_ok, val, pad_val)

    dst_off = oc_base + offs_ow
    tl.store(OUT + dst_off, result, mask=ow_ok)


class ModelNew(nn.Module):
    def __init__(self, in_channels, padding_value):
        super().__init__()
        self.in_channels = in_channels
        self.padding_value = padding_value

    def forward(self, x):
        B, C, H, W = x.shape
        OH = H + 2
        OW = W + 2
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 32
        grid = (B, C, OH, triton.cdiv(OW, BLOCK_SIZE))
        _exp_pad_kernel[grid](x, out, self.padding_value,
                              C, H, W, OH, OW,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out
