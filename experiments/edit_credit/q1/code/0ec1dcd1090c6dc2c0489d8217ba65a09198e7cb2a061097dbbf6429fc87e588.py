import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _channel_max_kernel(x_ptr, m_ptr, HW, C: tl.constexpr, BLOCK: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)
    base = x_ptr + pid_b * C * HW
    mbase = m_ptr + pid_b * HW
    hw = pid_hw * BLOCK + tl.arange(0, BLOCK)
    mask = hw < HW
    acc = tl.full((BLOCK,), float('-inf'), dtype=x_ptr.dtype.element_ty)
    for c in tl.static_range(C):
        v = tl.load(base + c * HW + hw, mask=mask)
        acc = tl.maximum(acc, v)
    tl.store(mbase + hw, acc, mask=mask)


@triton.jit
def _mul_kernel(x_ptr, m_ptr, out_ptr, scaling_factor, HW,
                C: tl.constexpr, BLOCK: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_hw = tl.program_id(1)
    b = pid_bc // C
    c = pid_bc % C
    base = x_ptr + pid_bc * HW
    obase = out_ptr + pid_bc * HW
    mbase = m_ptr + b * HW
    hw = pid_hw * BLOCK + tl.arange(0, BLOCK)
    mask = hw < HW
    v = tl.load(base + hw, mask=mask)
    m = tl.load(mbase + hw, mask=mask)
    res = v * scaling_factor * m
    tl.store(obase + hw, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.dims = dims
        self.scaling_factor = scaling_factor

    def forward(self, x):
        if self.dims != 1 or x.dim() != 4:
            x_max, _ = torch.max(x, dim=self.dims, keepdim=True)
            return torch.multiply(torch.multiply(x, self.scaling_factor), x_max)

        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        m = torch.empty((B, HW), dtype=x.dtype, device=x.device)
        BLOCK = 256
        n_hw = triton.cdiv(HW, BLOCK)
        _channel_max_kernel[(B, n_hw)](x, m, HW, C, BLOCK=BLOCK)
        _mul_kernel[(B * C, n_hw)](x, m, out, self.scaling_factor, HW,
                                   C, BLOCK=BLOCK)
        return out
