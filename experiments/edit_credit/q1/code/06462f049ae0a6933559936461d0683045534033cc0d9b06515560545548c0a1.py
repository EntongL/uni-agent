import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Y, HW, C, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    base = X + pid * HW + offs * HW
    x = tl.load(base, mask=mask, other=float("-inf"))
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
        y = torch.empty((B, HW), device=x.device, dtype=x.dtype)
        BLOCK_C = triton.next_power_of_2(C)
        _max_log2_kernel[(B * HW,)](x, y, HW, C, BLOCK_C)
        return y.view(B, 1, H, W)
