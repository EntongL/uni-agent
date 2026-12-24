import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_adaptive_maxpool2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    BLOCK: tl.constexpr,
):
    # Each program handles one (n, c, oh) and tiles over ow.
    pid = tl.program_id(0)
    oh = pid % OH
    tmp = pid // OH
    c = tmp % C
    n = tmp // C

    ih0 = (oh * H) // OH
    ih1 = ((oh + 1) * H) // OH
    base = (n * C + c) * H * W

    ow = 0
    while ow < OW:
        ow_off = ow + tl.arange(0, BLOCK)
        ow_mask = ow_off < OW
        iw0 = (ow_off * W) // OW
        iw1 = ((ow_off + 1) * W) // OW

        # seed with first input row (always has >=1 valid element)
        iw = iw0 + tl.arange(0, BLOCK)
        mask = (iw < iw1) & ow_mask
        v = tl.load(x_ptr + base + ih0 * W + iw, mask=mask,
                    other=0.0).to(tl.float32)
        best = v * tl.maximum(tl.minimum(v + 3.0, 6.0), 0.0) / 6.0
        for ih in range(ih0 + 1, ih1):
            v = tl.load(x_ptr + base + ih * W + iw, mask=mask,
                        other=0.0).to(tl.float32)
            hs = v * tl.maximum(tl.minimum(v + 3.0, 6.0), 0.0) / 6.0
            best = tl.maximum(best, hs)
        tl.store(out_ptr + pid * OW + ow_off, best, mask=ow_mask)
        ow += BLOCK


class ModelNew(nn.Module):
    def __init__(self, in_channels, pool_size):
        super().__init__()
        self.pool_size = pool_size

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OH, OW = self.pool_size
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        grid = (N * C * OH,)
        _hardswish_adaptive_maxpool2d_kernel[grid](
            x, out, N, C, H, W, OH, OW,
            BLOCK=128,
        )
        return out
