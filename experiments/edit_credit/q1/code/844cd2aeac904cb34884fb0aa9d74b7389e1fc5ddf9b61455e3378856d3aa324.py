import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Y, B, HW, C, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    bh = pid // HW
    hw0 = (pid % HW) * BLOCK_HW
    offs_hw = tl.arange(0, BLOCK_HW)
    hw_mask = offs_hw < HW
    m = float("-inf")
    for c in range(C):
        v = tl.load(X + (bh * C + c) * HW + hw0 + offs_hw, mask=hw_mask)
        m = tl.maximum(m, v)
    y = tl.log2(m)
    tl.store(Y + (bh * HW + hw0) + offs_hw, y, mask=hw_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        BLOCK_HW = triton.next_power_of_2(HW)
        nblk = (HW + BLOCK_HW - 1) // BLOCK_HW
        y = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        grid = B * nblk
        _max_log2_kernel[(grid,)](x, y, B, HW, C, BLOCK_HW)
        return y
