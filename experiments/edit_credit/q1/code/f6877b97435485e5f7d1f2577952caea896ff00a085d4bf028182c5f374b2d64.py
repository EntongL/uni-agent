import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(x_ptr, out_ptr,
                           B, C, L,
                           out_L,
                           kernel_size, stride, padding, dilation,
                           BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    # map pid -> (n, c)
    c = pid % C
    n = pid // C

    base = x_ptr + n * C * L + c * L
    out_base = out_ptr + n * C * out_L + c * out_L

    for o in tl.range(out_L):
        # gather window over input position o
        m = tl.full((BLOCK_K,), float('-inf'), tl.float32)
        for k in tl.range(kernel_size):
            ipos = o * stride - padding + k * dilation
            inb = (ipos >= 0) & (ipos < L)
            safe_ipos = tl.where(inb, ipos, 0)
            xv = tl.load(base + safe_ipos)
            val = tl.sqrt(xv)
            val = tl.where(inb, val, float('-inf'))
            m = tl.maximum(m, val)
        res = tl.max(m, 0)
        tl.store(out_base + o, res)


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
        BLOCK_K = max(16, ks)
        grid = (B * C,)
        _sqrt_maxpool1d_kernel[grid](x, out, B, C, L, out_L,
                                     ks, st, pd, di, BLOCK_K=BLOCK_K)
        return out
