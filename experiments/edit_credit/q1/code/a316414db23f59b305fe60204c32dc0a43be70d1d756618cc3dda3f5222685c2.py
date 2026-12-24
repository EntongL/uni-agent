import torch
import triton
import triton.language as tl


@triton.jit
def _amax_floor_kernel(x_ptr, out_ptr,
                       C, H, W,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    base = x_ptr + (b * C + c) * H * W
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < (H * W)
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    amax = tl.max(x, axis=0)
    floored = tl.floor(amax)
    tl.store(out_ptr + pid, floored)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, C), device=x.device, dtype=x.dtype)
        total = H * W
        BLOCK_SIZE = triton.next_power_of_2(total)
        _amax_floor_kernel[(B * C,)](x, out, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
