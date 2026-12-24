import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Y, HW, BLOCK_HW: tl.constexpr, C: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    hw0 = (pid % HW) * BLOCK_HW
    offs_hw = tl.arange(0, BLOCK_HW)
    offs_c = tl.arange(0, BLOCK_C)
    ptrs = X + (pid * C + offs_c)[:, None] * HW + (hw0 + offs_hw)[None, :]
    m = tl.max(tl.load(ptrs, mask=(offs_c < C)[:, None], other=float("-inf")), 0)
    y = tl.log2(m)
    tl.store(Y + pid * HW + hw0 + offs_hw, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        BLOCK_HW = triton.next_power_of_2(HW)
        BLOCK_C = triton.next_power_of_2(C)
        y = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        grid = B * ((HW + BLOCK_HW - 1) // BLOCK_HW)
        _max_log2_kernel[(grid,)](x, y, HW, BLOCK_HW, C, BLOCK_C)
        return y
