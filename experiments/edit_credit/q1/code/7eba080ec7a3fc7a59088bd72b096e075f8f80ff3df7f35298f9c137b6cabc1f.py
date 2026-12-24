import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_nearest_kernel(
    X, O,
    C, H, W,
    OW,
    SF,
    BLOCK_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    pid = tl.program_id(1)
    base_in = b * (C * H * W)
    base_out = b * (C * H * W * SF * SF)

    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = C * H * W * SF * SF
    mask = off < total

    # contiguous C-order within (c, h, w)
    w = off % OW
    t = off // OW
    h = t % (H * SF)
    c = t // (H * SF)

    sh = h // SF
    sw = w // SF

    src = ((c * H + sh) * W + sw)
    val = tl.load(X + base_in + src, mask=mask)
    tl.store(O + base_out + off, -val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        sf = self.scale_factor
        OH = H * sf
        OW = W * sf
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        per = C * H * W * sf * sf
        grid = (B, triton.cdiv(per, BLOCK_SIZE))
        _upsample_neg_nearest_kernel[grid](
            x, out, C, H, W, OW, sf, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
