import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_nearest_kernel(
    X, O,
    C, H, W,
    OH, OW,
    SF,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = C * H * W * OH * OW

    xw = idx % OW
    xh = (idx // OW) % OH
    xc = (idx // (OW * OH)) % C
    xb = idx // (OW * OH * C)

    sh = xh // SF
    sw = xw // SF

    # source index
    xidx = ((xb * C + xc) * H + sh) * W + sw

    mask = idx < total
    val = tl.load(X + xidx, mask=mask)
    tl.store(O + idx, -val, mask=mask)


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

        total = C * H * W * OH * OW
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _upsample_neg_nearest_kernel[grid](
            x, out, C, H, W, OH, OW, sf, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
