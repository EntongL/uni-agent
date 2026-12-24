import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Y,
                     M, C, H, W,
                     BLOCK_C: tl.constexpr,
                     BLOCK_H: tl.constexpr,
                     BLOCK_W: tl.constexpr):
    # Reference: y = log2(max(x, dim=1)), x contiguous with shape (M, C, H, W).
    # The channel axis (dim=1) is contiguous in memory, so for a fixed (m, hw)
    # the C values sit in one contiguous run of length C. We reduce that run
    # with a chunked power-of-2 max over the C axis (no huge tl.sum, no min()
    # on the grid). Output y has shape (M, 1, H, W) with layout (M*HW, HW, W, 1)
    # so its (m, h, w) element sits at flat index m*HW + hw.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    HW = H * W
    offs_hw = tl.arange(0, BLOCK_H * BLOCK_W)
    offs_c = tl.arange(0, BLOCK_C)
    for start in range(pid, M * HW, npg):
        m = start // HW
        hw = start % HW
        x_base = X + m * C * HW + hw
        cmax = -3.4028234663852886e38  # -fp32 max (no tl.finfo on older tl)
        c0 = 0
        while c0 < C:
            chunk = tl.load(x_base + (c0 + offs_c) * HW)
            cmax = tl.maximum(cmax, tl.max(chunk, 0))
            c0 = c0 + BLOCK_C
        yv = tl.log2(cmax)
        tl.store(Y + start + offs_hw, yv)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        assert len(shape) == 4
        M, C, H, W = shape
        out = torch.empty((M, 1, H, W), device=x.device, dtype=x.dtype)
        # Power-of-2 channel chunk; C (e.g. 128) is covered by the while loop.
        # Fixed grid of 256 programs looping tiles via tl.num_programs(0) so the
        # grid never exceeds the 65535 program limit.
        BLOCK_C = 64
        BLOCK_H = 1
        BLOCK_W = 64
        _max_log2_kernel[(256,)](x, out, M, C, H, W,
                                 BLOCK_C=BLOCK_C,
                                 BLOCK_H=BLOCK_H,
                                 BLOCK_W=BLOCK_W)
        return out
