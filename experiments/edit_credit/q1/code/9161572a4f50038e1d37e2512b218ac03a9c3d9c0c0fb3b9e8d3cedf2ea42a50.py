import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Y, BHW, HW, C, BLOCK_C: tl.constexpr):
    pid0 = tl.program_id(0)
    stride = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_C)
    cmask = offs < C
    for pid in tl.range(pid0, BHW, stride):
        base = X + pid * HW + offs * HW
        x = tl.load(base, mask=cmask, other=float("-inf"))
        m = tl.max(x, 0)
        m = tl.maximum(m, 1e-30)
        y = tl.log2(m)
        tl.store(Y + pid, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        BHW = B * HW
        y = torch.empty((BHW,), device=x.device, dtype=x.dtype)
        BLOCK_C = triton.next_power_of_2(C)
        _max_log2_kernel[(256,)](x, y, BHW, HW, C, BLOCK_C)
        return y.view(B, 1, H, W)
