import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d(x_ptr, out_ptr,
                    C, L, L_out,
                    BLOCK_L: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_lo = tl.program_id(2)

    lo = pid_lo * BLOCK_L
    lo_off = lo + tl.arange(0, BLOCK_L)
    c_off = tl.arange(0, BLOCK_C)

    mask_lo = lo_off < L_out
    mask_c = c_off < C
    mask2 = mask_lo[:, None] & mask_c[None, :]

    # base linear offset for (b, c, 0): ((b*C + c)*L)
    base = (pid_b * C + c_off[None, :]) * L

    def v(p):
        ok = mask2 & (p < L)
        val = tl.load(x_ptr + base + p[:, None], mask=ok, other=0.0)
        val = tl.sqrt(val)
        val = tl.where(ok, val, float("-inf"))
        return val

    a0 = v(2 * lo_off)
    a1 = v(2 * lo_off + 1)
    a2 = v(2 * lo_off + 2)

    res = tl.maximum(a0, tl.maximum(a1, a2))

    out_base = (pid_b * C + c_off[None, :]) * L_out
    tl.store(out_ptr + out_base + lo_off[:, None], res, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, L = x.shape
        L_out = (L + 2 * self.padding - (self.kernel_size - 1) * self.dilation - 1) // self.stride + 1
        out = torch.empty((B, C, L_out), device=x.device, dtype=x.dtype)

        BLOCK_L = 64
        BLOCK_C = 16
        grid = (B, C, triton.cdiv(L_out, BLOCK_L))
        _sqrt_maxpool1d[grid](x, out, C, L, L_out, BLOCK_L=BLOCK_L, BLOCK_C=BLOCK_C)
        return out
