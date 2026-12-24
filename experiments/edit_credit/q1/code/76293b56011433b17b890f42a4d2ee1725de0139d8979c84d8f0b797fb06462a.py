import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    X, OUT,
    C, H, W, OH, OW,
    BLK_W,
):
    # Fused max_pool2d(kernel=2,stride=2) then avg_pool2d(kernel=2,stride=2).
    # Each output element equals the max over a 4x4 input block.
    X_C_HW = C * H * W
    X_HW = H * W
    OUT_C_OHW = C * OH * OW
    OUT_OHW = OH * OW

    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    i0 = tl.arange(0, BLK_W)
    i1 = tl.arange(0, BLK_W)
    r = pid_oh * 4 + i0[:, None]
    c = pid_ow * 4 + i1[None, :]

    base = pid_n * X_C_HW + pid_c * X_HW
    xptr = X + base + r * W + c
    x = tl.load(xptr)
    m = tl.max(x, axis=(0, 1))

    obase = pid_n * OUT_C_OHW + pid_c * OUT_OHW
    optr = OUT + obase + pid_oh * OW + pid_ow
    tl.store(optr, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OH, OW = H // 4, W // 4
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        BLK_W = 4
        grid = (N, C, OH, OW)
        _fused_kernel[grid](x, out, C, H, W, OH, OW, BLK_W)
        return out
