import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(x_ptr, out_ptr,
                           C, L, out_L,
                           kernel_size, stride, padding, dilation,
                           BLOCK_O: tl.constexpr,
                           BLOCK_K: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_om = tl.program_id(2)

    o0 = pid_om * BLOCK_O
    offs_o = o0 + tl.arange(0, BLOCK_O)
    offs_k = tl.arange(0, BLOCK_K)

    base = x_ptr + pid_n * C * L + pid_c * L
    out_base = out_ptr + pid_n * C * out_L + pid_c * out_L

    ipos = offs_o[:, None] * stride - padding + offs_k[None, :] * dilation
    inb = (ipos >= 0) & (ipos < L)
    safe = tl.where(inb, ipos, 0)
    xv = tl.load(base + safe)
    xv = tl.where(inb, xv, 0.0)
    res = tl.sqrt(xv)
    res = tl.where(inb, res, float('-inf'))
    res = tl.max(res, 1)
    res = tl.where(offs_o < out_L, res, 0.0)
    tl.store(out_base + offs_o, res, mask=offs_o < out_L)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        x = x.contiguous()
        B, C, L = x.shape
        ks = self.kernel_size
        st = self.stride
        pd = self.padding
        di = self.dilation
        out_L = (L + 2 * pd - di * (ks - 1) - 1) // st + 1

        out = torch.empty((B, C, out_L), device=x.device, dtype=x.dtype)
        BLOCK_K = triton.next_power_of_2(ks)
        BLOCK_O = 32
        grid = (B, C, triton.cdiv(out_L, BLOCK_O))
        _sqrt_maxpool1d_kernel[grid](x, out, C, L, out_L,
                                     ks, st, pd, di,
                                     BLOCK_O=BLOCK_O, BLOCK_K=BLOCK_K)
        return out
