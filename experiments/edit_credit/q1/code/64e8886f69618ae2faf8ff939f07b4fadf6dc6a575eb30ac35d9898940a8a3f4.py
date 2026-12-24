import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(x_ptr, out_ptr, C, HW, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * C * HW

    best_val = tl.full((), float("-inf"), dtype=tl.float32)
    best_idx = tl.zeros((), dtype=tl.int32)

    for c in range(C):
        offs = tl.arange(0, BLOCK_HW)
        mask = offs < HW
        x = tl.load(base + c * HW + offs, mask=mask, other=float("-inf")).to(tl.float32)
        sig = tl.sigmoid(x)
        s = x * sig
        # where mask false, force to -inf so it never wins
        s = tl.where(mask, s, float("-inf"))
        max_s = tl.max(s, 0)
        max_off = tl.argmax(s, 0)
        if (max_s > best_val) or (c == 0):
            best_val = max_s
            best_idx = max_off

    tl.store(out_ptr + pid, best_idx)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B,), dtype=torch.int64, device=x.device)
        BLOCK_HW = triton.next_power_of_2(HW)
        _silu_argmax_kernel[(B,)](x, out, C, HW, BLOCK_HW=BLOCK_HW)
        return out
