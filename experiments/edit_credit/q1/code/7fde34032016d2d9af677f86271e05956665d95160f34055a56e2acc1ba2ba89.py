import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_prelu_kernel(
    x_ptr,
    w_ptr,   # PReLU weight [C]
    b_ptr,   # PReLU bias   [C]
    out_ptr,
    M,
    C: tl.constexpr,
    BLOCK_M: tl.constexpr,
    CP: tl.constexpr,
):
    pid = tl.program_id(0)
    m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m < M
    c = tl.arange(0, CP)

    xoffs = m[:, None] * C + c[None, :]
    mask = m_mask[:, None] & (c[None, :] < C)

    x = tl.load(x_ptr + xoffs, mask=mask, other=0.0)
    e = tl.exp(x)                       # elementwise exp, in-kernel

    w = tl.load(w_ptr + c, mask=(c < C), other=0.0)
    b = tl.load(b_ptr + c, mask=(c < C), other=0.0)

    out = e * w[None, :] + b[None, :]   # PReLU: y = x*w + b (elementwise per channel)
    out = tl.where(mask, out, 0.0)

    tl.store(out_ptr + xoffs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.prelu = nn.PReLU(in_features)

    def forward(self, x):
        x4 = x.contiguous()
        C = x4.shape[-1]
        M = x4.numel() // C
        dev = x4.device

        x_2d = x4.reshape(M, C)
        w = self.prelu.weight.data
        b = self.prelu.bias.data

        out = torch.empty_like(x4)
        out_2d = out.reshape(M, C)

        BLOCK_M = 64
        CP = 1
        while CP < C:
            CP *= 2
        grid = (triton.cdiv(M, BLOCK_M),)
        _exp_prelu_kernel[grid](
            x_2d, w, b, out_2d, M, C=C, BLOCK_M=BLOCK_M, CP=CP,
        )
        return out
