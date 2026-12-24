import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_adaptive_maxpool2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    TOTAL,
):
    # Fixed grid of programs; each loops over output elements.
    num = tl.num_programs(0)
    for pid in range(tl.program_id(0), TOTAL, num):
        ow = pid % OW
        tmp = pid // OW
        oh = tmp % OH
        tmp = tmp // OH
        c = tmp % C
        n = tmp // C

        ih0 = (oh * H) // OH
        ih1 = ((oh + 1) * H) // OH
        iw0 = (ow * W) // OW
        iw1 = ((ow + 1) * W) // OW

        base = (n * C + c) * H * W
        best = tl.full([1], float('-inf'), dtype=tl.float32)
        for ih in range(ih0, ih1):
            for iw in range(iw0, iw1):
                v = tl.load(x_ptr + base + ih * W + iw).to(tl.float32)
                hs = v * tl.maximum(tl.minimum(v + 3.0, 6.0), 0.0) / 6.0
                best = tl.maximum(best, hs)

        tl.store(out_ptr + pid, tl.max(best))


class ModelNew(nn.Module):
    def __init__(self, in_channels, pool_size):
        super().__init__()
        self.pool_size = pool_size

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OH, OW = self.pool_size
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        total = N * C * OH * OW
        grid = (256,)
        _hardswish_adaptive_maxpool2d_kernel[grid](
            x, out, N, C, H, W, OH, OW, total,
        )
        return out
