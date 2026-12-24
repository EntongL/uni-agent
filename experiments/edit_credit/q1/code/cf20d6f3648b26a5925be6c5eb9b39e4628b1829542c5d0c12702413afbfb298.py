import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_kernel(
    X, Out,
    N, C, H, W,
    OH, OW,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles one output position (n, c, oh, ow)
    pid = tl.program_id(0)

    # Decompose pid into (n, c, oh, ow)
    ow = pid % OW
    tmp = pid // OW
    oh = tmp % OH
    tmp = tmp // OH
    c = tmp % C
    n = tmp // C

    # 2x2 block: input rows 2*oh, 2*oh+1; cols 2*ow, 2*ow+1
    base = ((n * C + c) * H) * W

    r0c0 = tl.load(X + base + (2 * oh) * W + (2 * ow))
    r0c1 = tl.load(X + base + (2 * oh) * W + (2 * ow + 1))
    r1c0 = tl.load(X + base + ((2 * oh + 1)) * W + (2 * ow))
    r1c1 = tl.load(X + base + ((2 * oh + 1)) * W + (2 * ow + 1))

    # ReLU
    r0c0 = tl.maximum(r0c0, 0)
    r0c1 = tl.maximum(r0c1, 0)
    r1c0 = tl.maximum(r1c0, 0)
    r1c1 = tl.maximum(r1c1, 0)

    avg = (r0c0 + r0c1 + r1c0 + r1c1) * 0.25

    out_idx = ((n * C + c) * OH + oh) * OW + ow
    tl.store(Out + out_idx, avg)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, H, W = x.shape
        OH = H // 2
        OW = W // 2

        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        total = N * C * OH * OW
        grid = (total,)
        _relu_avgpool2d_kernel[grid](
            x, out,
            N, C, H, W,
            OH, OW,
            BLOCK_SIZE=1,
        )
        return out
