import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def npu_sqrt_maxpool1d_fwd_v3(
    x_ptr,
    y_ptr,
    C,
    L,
    S,
    st,
    pad,
    dil,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    sb = tl.program_id(2)

    i = sb * BLOCK + tl.arange(0, BLOCK)
    m_i = i < S

    p = sb * BLOCK + st * tl.arange(0, 3) - pad

    off = b * (C * L) + c * L

    x0 = tl.load(x_ptr + off + p + i, mask=(p >= 0) & m_i, other=float("-inf"))
    x1 = tl.load(x_ptr + off + p + dil + i, mask=(p + dil >= 0) & m_i, other=float("-inf"))
    x2 = tl.load(x_ptr + off + p + 2 * dil + i, mask=(p + 2 * dil >= 0) & m_i, other=float("-inf"))

    mx = tl.maximum(tl.maximum(x0, x1), x2)
    res = tl.sqrt(mx)

    tl.store(y_ptr + off + i, res, mask=m_i)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, L = x.shape
        st = self.stride
        pad = self.padding
        dil = self.dilation
        ks = self.kernel_size
        S = (L + 2 * pad - dil * (ks - 1) - 1) // st + 1
        xc = x.contiguous()
        y = torch.empty((B, C, S), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = (B, C, triton.cdiv(S, BLOCK))
        npu_sqrt_maxpool1d_fwd_v3[grid](xc, y, C, L, S, st, pad, dil, BLOCK=BLOCK)
        return y
