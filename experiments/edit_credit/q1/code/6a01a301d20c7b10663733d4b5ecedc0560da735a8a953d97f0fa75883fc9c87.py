import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_reduce_kernel(x_ptr, m_ptr,
                       B, C, H, W,
                       BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    HW = H * W
    off_hw = pid_hw * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_hw = off_hw < HW

    m = tl.full([BLOCK_SIZE], float("-inf"), dtype=tl.float32)
    for c in tl.range(0, C):
        base = pid_b * C * HW + c * HW + off_hw
        val = tl.load(x_ptr + base, mask=mask_hw, other=float("-inf"))
        m = tl.maximum(m, val)

    mval = tl.max(m)

    out_hw = pid_b * HW + off_hw
    tl.store(m_ptr + out_hw, mval, mask=mask_hw)


@triton.jit
def _mul_kernel(x_ptr, m_ptr, out_ptr, scaling_factor,
                B, C, H, W,
                BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)

    HW = H * W
    off_hw = pid_hw * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_hw = off_hw < HW

    x_base = pid_b * C * HW + pid_c * HW + off_hw
    x = tl.load(x_ptr + x_base, mask=mask_hw, other=0.0)
    m = tl.load(m_ptr + (pid_b * HW + off_hw), mask=mask_hw, other=0.0)

    out = (x * scaling_factor) * m
    tl.store(out_ptr + x_base, out, mask=mask_hw)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.dims = dims
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        BLOCK_SIZE = 256

        out = torch.empty_like(x)
        m = torch.empty((B, HW), device=x.device, dtype=x.dtype)

        _max_reduce_kernel[(B, triton.cdiv(HW, BLOCK_SIZE))](
            x, m, B, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        _mul_kernel[(B, C, triton.cdiv(HW, BLOCK_SIZE))](
            x, m, out, self.scaling_factor, B, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
