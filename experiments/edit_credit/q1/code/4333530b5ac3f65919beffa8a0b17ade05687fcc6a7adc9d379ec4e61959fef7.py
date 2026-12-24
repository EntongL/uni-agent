import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    X, OUT,
    C, H, W, OH, OW,
    BLK_W: tl.constexpr,
):
    # Fused max_pool2d(kernel=2,stride=2) then avg_pool2d(kernel=2,stride=2).
    # Each output element equals the max over a 4x4 input block.
    # We build a 16-element (4x4) tile as a flat 1D vector and take a 1-axis max.
    X_HW = H * W
    OUT_OHW = OH * OW

    pid_nc = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    # 4x4 block as a 1D vector of 16 rows, row = i (0..15) -> (r=i//4, c=i%4)
    i = tl.arange(0, BLK_W * BLK_W)
    r = i // BLK_W
    c = i % BLK_W

    r = pid_oh * 4 + r
    c = pid_ow * 4 + c

    base = pid_nc * X_HW
    xptr = X + base + r * W + c
    x = tl.load(xptr)
    m = tl.max(x, axis=0)

    obase = pid_nc * OUT_OHW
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
        grid = (N * C, OH, OW)
        _fused_kernel[grid](x, out, C, H, W, OH, OW, BLK_W)
        return out
