import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_nearest_kernel(
    in_ptr, out_ptr,
    B, C, H, W,
    SF,
    OH, OW,
    N_OUT,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N_OUT

    n_in = H * W
    n_c = C * n_in
    n_b = B * n_c

    # linear index over (B, C, OH, OW)
    ow = offs % OW
    rem = offs // OW
    oh = rem % OH
    rem = rem // OH
    c = rem % C
    b = rem // C

    ih = oh // SF
    iw = ow // SF

    # source linear index (B, C, H, W)
    in_lin = ((b * C + c) * H + ih) * W + iw

    vals = tl.load(in_ptr + in_lin, mask=mask)
    vals = -vals
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        SF = self.scale_factor
        OH = H * SF
        OW = W * SF
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)
        N_OUT = B * C * OH * OW
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N_OUT, BLOCK_SIZE),)
        _upsample_neg_nearest_kernel[grid](
            x, out,
            B, C, H, W,
            SF,
            OH, OW,
            N_OUT,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
