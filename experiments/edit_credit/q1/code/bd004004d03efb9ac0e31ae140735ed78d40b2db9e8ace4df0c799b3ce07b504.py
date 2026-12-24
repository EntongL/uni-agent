import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_scalar_kernel(X, Out,
                                  NC, H, W, OH, OW,
                                  TOTAL_OUT):
    """Each program handles one output element (scalar loads)."""
    pid = tl.program_id(0)

    # Decompose pid into (nc, oh, ow)
    ow = pid % OW
    tmp = pid // OW
    oh = tmp % OH
    nc = tmp // OH

    n = nc // 1  # C=1 in this problem, but let's be general
    # Actually C is passed implicitly; nc = n*C + c, and we just use nc as linear index into planes
    # base offset for plane nc
    base_in = nc * H * W
    base_out = nc * OH * OW

    # 2x2 window positions
    h0 = 2 * oh
    h1 = 2 * oh + 1
    w0 = 2 * ow
    w1 = 2 * ow + 1

    # Load 4 scalar values
    x00 = tl.load(X + base_in + h0 * W + w0)
    x01 = tl.load(X + base_in + h0 * W + w1)
    x10 = tl.load(X + base_in + h1 * W + w0)
    x11 = tl.load(X + base_in + h1 * W + w1)

    # ReLU
    r00 = tl.maximum(x00, 0.0)
    r01 = tl.maximum(x01, 0.0)
    r10 = tl.maximum(x10, 0.0)
    r11 = tl.maximum(x11, 0.0)

    # Average
    val = (r00 + r01 + r10 + r11) * 0.25

    # Store
    tl.store(Out + base_out + oh * OW + ow, val)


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
        TOTAL_OUT = NC * OH * OW

        _relu_avgpool2d_scalar_kernel[(TOTAL_OUT,)](
            x, out,
            NC, H, W, OH, OW,
            TOTAL_OUT,
        )
        return out
