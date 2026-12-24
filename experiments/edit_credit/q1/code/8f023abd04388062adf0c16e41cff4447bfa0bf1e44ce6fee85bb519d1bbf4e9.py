import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_kernel(
    X_ptr, OUT_ptr,
    N, C, H, W,
    OH, OW,
):
    """Fused ReLU + AvgPool2d(kernel=2, stride=2).
    Each program handles one output element (n, c, oh, ow).
    Output[n,c,oh,ow] = mean(relu(x[n,c,2*oh:2*oh+2, 2*ow:2*ow+2]))
    """
    pid = tl.program_id(0)

    # Decompose linear pid into (n, c, oh, ow)
    ow = pid % OW
    tmp = pid // OW
    oh = tmp % OH
    tmp = tmp // OH
    c = tmp % C
    n = tmp // C

    base = X_ptr + n * (C * H * W) + c * (H * W)

    r0c0 = tl.maximum(tl.load(base + (2 * oh) * W + (2 * ow)), 0.0)
    r0c1 = tl.maximum(tl.load(base + (2 * oh) * W + (2 * ow + 1)), 0.0)
    r1c0 = tl.maximum(tl.load(base + (2 * oh + 1) * W + (2 * ow)), 0.0)
    r1c1 = tl.maximum(tl.load(base + (2 * oh + 1) * W + (2 * ow + 1)), 0.0)

    result = (r0c0 + r0c1 + r1c0 + r1c1) * 0.25

    out_idx = n * (C * OH * OW) + c * (OH * OW) + oh * OW + ow
    tl.store(OUT_ptr + out_idx, result)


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
        )
        return out
