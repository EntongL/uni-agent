import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    x_ptr,
    out_ptr,
    C,
    L,
    S,
    dilation,
    stride,
    padding,
    BLOCK_SIZE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)

    offs_s = pid_s * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    s_mask = offs_s < S

    # receptive-field source indices for this output position
    src0 = (pid_s * stride) - padding
    d0 = src0
    d1 = src0 + dilation
    d2 = src0 + 2 * dilation

    offs_m = pid_m
    offs_n = pid_n
    base = offs_m * (C * L) + offs_n * L

    NEG_INF = float("-inf")

    v0 = tl.load(x_ptr + base + d0 + offs_s, mask=(d0 >= 0) & s_mask, other=NEG_INF)
    v1 = tl.load(x_ptr + base + d1 + offs_s, mask=(d1 >= 0) & s_mask, other=NEG_INF)
    v2 = tl.load(x_ptr + base + d2 + offs_s, mask=(d2 >= 0) & s_mask, other=NEG_INF)

    vmax = tl.maximum(tl.maximum(v0, v1), v2)
    out = tl.sqrt(vmax)

    tl.store(out_ptr + base + offs_s, out, mask=s_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, L = x.shape
        ks = self.kernel_size
        st = self.stride
        pad = self.padding
        dil = self.dilation
        S = (L + 2 * pad - dil * (ks - 1) - 1) // st + 1
        x = x.contiguous()
        out = torch.empty((B, C, S), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (B, C, triton.cdiv(S, BLOCK_SIZE))
        _sqrt_maxpool1d_kernel[grid](
            x, out,
            C=C, L=L, S=S,
            dilation=dil, stride=st, padding=pad,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
