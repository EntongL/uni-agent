import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_kernel(
    X, Out,
    N, C, H, W, OH, OW,
    K,
    BLK_NC: tl.constexpr,
):
    # each program handles one (oh, ow) output spatial tile column block over all (n,c)
    oh = tl.program_id(0)
    ow = tl.program_id(1)

    if (oh >= OH) or (ow >= OW):
        return

    # 2x2 window input coords
    ih0 = 2 * oh
    ih1 = 2 * oh + 1
    iw0 = 2 * ow
    iw1 = 2 * ow + 1

    # x base pointer: X[n, c, h, w] contiguous -> offset = ((n*C + c)*H + h)*W + w
    NC = N * C

    for nc0 in range(0, NC, BLK_NC):
        nc = nc0 + tl.arange(0, BLK_NC)
        mask_nc = nc < NC
        n = nc // C
        c = nc % C
        base = (nc * H + ih0) * W + iw0

        v00 = tl.load(X + base, mask=mask_nc, other=0.0)
        v01 = tl.load(X + base + 1, mask=mask_nc, other=0.0)
        v10 = tl.load(X + base + W, mask=mask_nc, other=0.0)
        v11 = tl.load(X + base + W + 1, mask=mask_nc, other=0.0)

        v00 = tl.maximum(v00, 0.0)
        v01 = tl.maximum(v01, 0.0)
        v10 = tl.maximum(v10, 0.0)
        v11 = tl.maximum(v11, 0.0)

        avg = (v00 + v01 + v10 + v11) * (0.25)

        obase = (nc * OH + oh) * OW + ow
        tl.store(Out + obase, avg, mask=mask_nc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OH = H // 2
        OW = W // 2
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        NC = N * C
        BLK_NC = 32
        # grid over (oh, ow); loop over nc inside
        grid = (OH, OW)
        _relu_avgpool2d_kernel[grid](
            x, out,
            N, C, H, W, OH, OW,
            2,
            BLK_NC=BLK_NC,
        )
        return out


def get_inputs():
    return [torch.randn(1, 1, 4, 4)]


def get_init_inputs():
    return []
