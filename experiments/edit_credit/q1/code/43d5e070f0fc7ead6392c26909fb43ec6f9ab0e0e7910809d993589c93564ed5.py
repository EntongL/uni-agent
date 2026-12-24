import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_c_kernel(x_ptr, out_ptr, HW, C, BLOCK_C: tl.constexpr):
    # x is contiguous (B, C, HW).  Each program handles one (b, hw) position
    # and computes argmax over the C channels of silu(x).
    pid = tl.program_id(0)          # flattened over B * HW
    b = pid // HW
    hw = pid % HW

    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    # element (b, c, hw) is at b*C*HW + c*HW + hw
    x = tl.load(x_ptr + b * C * HW + offs * HW + hw, mask=mask, other=float("-inf")).to(tl.float32)
    sig = tl.sigmoid(x)
    s = x * sig
    s = tl.where(mask, s, float("-inf"))
    best = tl.argmax(s, 0)
    tl.store(out_ptr + pid, best)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B * HW,), dtype=torch.int64, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        _silu_argmax_c_kernel[(B * HW,)](x, out, HW, C, BLOCK_C=BLOCK_C)
        return out
