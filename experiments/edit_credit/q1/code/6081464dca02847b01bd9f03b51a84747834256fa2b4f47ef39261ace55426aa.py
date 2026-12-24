import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    X, OUT,
    H, W, OH, OW,
):
    # Fused  max_pool2d(kernel=2, stride=2)  followed by  avg_pool2d(kernel=2, stride=2).
    #
    # max_pool2d produces a 2x2 subpool mp(a,b) = max over the 2x2 input block
    #   rows {2a, 2a+1}, cols {2b, 2b+1}.
    # avg_pool2d then averages the 2x2 window of subpools:
    #   out(a,b) = (1/4) * sum_{i in {0,1}, j in {0,1}} mp(a+i, b+j)
    #
    # So each output element is the MEAN of the 4 subpool maxima that cover its
    # 4x4 input block (rows 4a..4a+3, cols 4b..4b+3). This is NOT the max over the
    # 4x4 block (a mean of maxima is generally smaller than the overall max).
    #
    # Each subpool is a 2x2 block; its max is the max of 4 scalars, computed with
    # tl.maximum (no reduce/axis calls). The 4 subpool maxima are then averaged
    # with explicit additions and a * 0.25 multiply (no integer-division rounding).

    X_HW = H * W
    OUT_OHW = OH * OW

    pid_nc = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    base = pid_nc * X_HW
    rbase = pid_oh * 4
    cbase = pid_ow * 4

    # --- four 2x2 subpool maxima, each = max of 4 scalars ---
    # subpool (a, b): rows {2a, 2a+1}, cols {2b, 2b+1}
    p00 = tl.maximum(tl.maximum(tl.load(X + base + rbase * W + cbase),
                                tl.load(X + base + rbase * W + cbase + 1)),
                     tl.maximum(tl.load(X + base + (rbase + 1) * W + cbase),
                                tl.load(X + base + (rbase + 1) * W + cbase + 1)))

    p01 = tl.maximum(tl.maximum(tl.load(X + base + rbase * W + cbase + 2),
                                tl.load(X + base + rbase * W + cbase + 3)),
                     tl.maximum(tl.load(X + base + (rbase + 1) * W + cbase + 2),
                                tl.load(X + base + (rbase + 1) * W + cbase + 3)))

    p10 = tl.maximum(tl.maximum(tl.load(X + base + (rbase + 2) * W + cbase),
                                tl.load(X + base + (rbase + 2) * W + cbase + 1)),
                     tl.maximum(tl.load(X + base + (rbase + 3) * W + cbase),
                                tl.load(X + base + (rbase + 3) * W + cbase + 1)))

    p11 = tl.maximum(tl.maximum(tl.load(X + base + (rbase + 2) * W + cbase + 2),
                                tl.load(X + base + (rbase + 2) * W + cbase + 3)),
                     tl.maximum(tl.load(X + base + (rbase + 3) * W + cbase + 2),
                                tl.load(X + base + (rbase + 3) * W + cbase + 3)))

    # --- avg_pool2d: mean of the four subpool maxima ---
    val = (p00 + p01 + p10 + p11) * 0.25

    obase = pid_nc * OUT_OHW
    tl.store(OUT + obase + pid_oh * OW + pid_ow, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OH, OW = H // 4, W // 4
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        grid = (N * C, OH, OW)
        _fused_kernel[grid](x, out, H, W, OH, OW)
        return out
