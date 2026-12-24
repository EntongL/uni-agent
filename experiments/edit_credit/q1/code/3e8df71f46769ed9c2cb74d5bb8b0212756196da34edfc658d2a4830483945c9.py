import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Y, BHW, HW, C, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    hw0 = (pid % HW) * BLOCK_HW
    offs_c = tl.arange(0, C)
    offs_hw = tl.arange(0, BLOCK_HW)
    m = float("-inf")
    for c in range(C):
        m = tl.maximum(m, tl.load(X + (c * HW) + hw0 + offs_hw))
    y = tl.log2(m)
    tl.store(Y + pid, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        BLOCK_HW = 128
        nblk = (HW + BLOCK_HW - 1) // BLOCK_HW
        BHW = B * HW
        y = torch.empty((BHW,), device=x.device, dtype=x.dtype)
        grid = B * nblk
        _max_log2_kernel[(grid,)](x, y, BHW, HW, C, BLOCK_HW)
        return y.view(B, 1, H, W)
