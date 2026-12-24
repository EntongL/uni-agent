import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Y, BHW, HW, C, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    if pid < BHW:
        offs_c = tl.arange(0, C)
        offs_hw = tl.arange(0, BLOCK_HW)
        ptrs = X + (pid * C + offs_c)[:, None] * HW + offs_hw[None, :]
        m = tl.max(tl.load(ptrs), 0)
        y = tl.log2(m)
        tl.store(Y + pid * HW + offs_hw, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        BHW = B * HW
        BLOCK_HW = triton.next_power_of_2(HW)
        y = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        grid = min(BHW, 65535)
        _max_log2_kernel[(grid,)](x, y, BHW, HW, C, BLOCK_HW)
        return y
