import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(X, Y,
                           L, Lp,
                           kernel_size, stride, padding, dilation,
                           BLOCK_L: tl.constexpr,
                           MAXK: tl.constexpr):
    row = tl.program_id(0)
    o0 = tl.program_id(1) * BLOCK_L

    base = row * L

    offs_o = o0 + tl.arange(0, BLOCK_L)
    offs_k = tl.arange(0, MAXK)

    # for each output index o, pooled over k: in = (o*stride - padding) + k*dilation
    # build a [BLOCK_L, MAXK] position matrix
    i = offs_o[:, None] * stride - padding
    pos = i + offs_k[None, :] * dilation

    k_ok = offs_k[None, :] < kernel_size
    inb = (pos >= 0) & (pos < L) & k_ok
    ok = inb & (offs_o[:, None] < Lp)

    x = tl.load(X + base + pos, mask=ok, other=0.0)
    x = tl.sqrt(x)
    x = tl.where(inb & (offs_o[:, None] < Lp), x, float('-inf'))

    mx = tl.max(x, axis=1)

    out_mask = offs_o < Lp
    tl.store(Y + row * Lp + offs_o, mx, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        N, C, L = x.shape
        ks = self.kernel_size
        st = self.stride
        pad = self.padding
        dil = self.dilation

        Lp = (L + 2 * pad - dil * (ks - 1) - 1) // st + 1

        y = torch.empty((N, C, Lp), device=x.device, dtype=x.dtype)

        BLOCK_L = 128

        _sqrt_maxpool1d_kernel[(N * C, triton.cdiv(Lp, BLOCK_L))](
            x, y, L, Lp, ks, st, pad, dil,
            BLOCK_L=BLOCK_L, MAXK=ks,
        )
        return y
