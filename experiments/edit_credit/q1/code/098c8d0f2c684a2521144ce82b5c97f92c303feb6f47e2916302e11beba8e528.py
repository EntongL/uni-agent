import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_kernel(
    X, OUT,
    H, W, OH, OW,
    C, N,
):
    """
    Fused ReLU + AvgPool2d(kernel_size=2, stride=2) kernel.
    Each program computes one output element by loading 2x2 input block,
    applying ReLU, and averaging.
    """
    pid = tl.program_id(0)

    # Decompose pid into (n, c, oh, ow)
    ow = pid % OW
    tmp = pid // OW
    oh = tmp % OH
    tmp = tmp // OH
    c = tmp % C
    n = tmp // C

    # Base offset into input for this (n, c)
    base = ((n * C + c) * H) * W

    # Top-left corner of the 2x2 window
    ih0 = oh * 2
    iw0 = ow * 2

    # Load 4 elements of the 2x2 block, apply ReLU, sum
    # Element (0,0)
    v00 = tl.load(X + base + (ih0) * W + iw0)
    v00 = tl.maximum(v00, tl.zeros((1,), dtype=X.dtype.element_ty))
    # Element (0,1)
    v01 = tl.load(X + base + (ih0) * W + (iw0 + 1))
    v01 = tl.maximum(v01, tl.zeros((1,), dtype=X.dtype.element_ty))
    # Element (1,0)
    v10 = tl.load(X + base + (ih0 + 1) * W + iw0)
    v10 = tl.maximum(v10, tl.zeros((1,), dtype=X.dtype.element_ty))
    # Element (1,1)
    v11 = tl.load(X + base + (ih0 + 1) * W + (iw0 + 1))
    v11 = tl.maximum(v11, tl.zeros((1,), dtype=X.dtype.element_ty))

    result = (v00 + v01 + v10 + v11) / 4.0

    out_idx = ((n * C + c) * OH + oh) * OW + ow
    tl.store(OUT + out_idx, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, H, W = x.shape
        KS = 2
        SS = 2
        OH = (H - KS) // SS + 1
        OW = (W - KS) // SS + 1

        x = x.contiguous()
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)

        total_elements = N * C * OH * OW
        grid = (total_elements,)

        _relu_avgpool2d_kernel[grid](
            x, out,
            H, W, OH, OW,
            C, N,
        )
        return out
