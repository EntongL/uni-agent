import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_pad_kernel(X, Out,
                    B, C, H, W, OH, OW,
                    padding_value,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    total = B * C * OH * OW

    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # Decompose linear index into (b, c, oh, ow)
    # linear = ((b * C + c) * OH + oh) * OW + ow
    ow = offs % OW
    tmp = offs // OW
    oh = tmp % OH
    tmp2 = tmp // OH
    c = tmp2 % C
    b = tmp2 // C

    # Boundary check: padding if oh==0 or oh==OH-1 or ow==0 or ow==OW-1
    is_pad = (oh == 0) | (oh == OH - 1) | (ow == 0) | (ow == OW - 1)

    # Source index for non-pad elements
    sh = oh - 1
    sw = ow - 1
    # src linear index in X: ((b * C + c) * H + sh) * W + sw
    src_idx = ((b * C + c) * H + sh) * W + sw

    # Load source (safe because we mask with is_pad later, but need valid indices)
    # Use a safe index to avoid OOB for pad positions
    safe_sh = tl.where(is_pad, 0, sh)
    safe_sw = tl.where(is_pad, 0, sw)
    safe_src_idx = ((b * C + c) * H + safe_sh) * W + safe_sw

    x_val = tl.load(X + safe_src_idx, mask=mask & (~is_pad), other=0.0)
    exp_val = tl.exp(x_val)

    result = tl.where(is_pad, padding_value, exp_val)
    result = tl.where(mask, result, 0.0)

    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, padding_value):
        super().__init__()
        self.in_channels = in_channels
        self.padding_value = padding_value

    def forward(self, x):
        B, C, H, W = x.shape
        OH = H + 2
        OW = W + 2
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)

        total = B * C * OH * OW
        BLOCK_SIZE = 1024
        num_blocks = tl.cdiv(total, BLOCK_SIZE)

        _exp_pad_kernel[(num_blocks,)](
            x, out,
            B, C, H, W, OH, OW,
            self.padding_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
