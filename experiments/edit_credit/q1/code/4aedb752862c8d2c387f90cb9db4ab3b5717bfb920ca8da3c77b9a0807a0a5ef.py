import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(X, W, B, OUT,
                   Bsz, Cin, Cout, K, Wlen, L,
                   KPAD: tl.constexpr,
                   BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    nblk = tl.cdiv(Wlen, BLOCK_M)
    b = pid // nblk
    mblk = pid % nblk

    offs_c = tl.arange(0, Cout)
    offs_m = mblk * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < Wlen
    # (Cout, Cin, K)
    w = tl.load(W + (offs_c[:, None, None] * Cin + offs_m[None, :, None]) * K
                + tl.arange(0, KPAD)[None, None, :])
    bias = tl.load(B + offs_c)
    acc = tl.zeros((Cout, BLOCK_M), dtype=X.dtype.element_ty)
    for cin in range(Cin):
        xb = tl.load(X + ((b * Cin + cin) * Wlen + offs_m)[:, None] * K
                     + tl.arange(0, KPAD)[None, :], mask=m_mask[:, None])
        acc += tl.sum(w[:, cin, :] * xb[None, :, :], 2)
    acc += bias[:, None]
    tl.store(OUT + (b * Cout + offs_c[:, None]) * L + offs_m[None, :],
             acc, mask=m_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.transpose_dim = transpose_dim
        # capture the reference's exact conv1d weights/biases once, then reuse
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size,
                                  stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size,
                               stride=stride, padding=padding)
        self._w1 = self.transpose.weight.detach()
        self._b1 = self.transpose.bias.detach()
        self._w2 = self.conv1d.weight.detach()
        self._b2 = self.conv1d.bias.detach()
        self._init = False

    def _conv(self, X, W, B, Cin, Cout, K, Wlen, L, BLOCK_M):
        KPAD = 16
        while KPAD < K:
            KPAD *= 2
        OUT = torch.empty((X.size(0), Cout, L), device=X.device, dtype=X.dtype)
        grid = (X.size(0) * triton.cdiv(Wlen, BLOCK_M),)
        _conv1d_kernel[grid](X, W, B, OUT, X.size(0), Cin, Cout, K, Wlen, L,
                            KPAD=KPAD, BLOCK_M=BLOCK_M, BLOCK_K=16)
        return OUT

    def forward(self, x):
        if not self._init:
            dev = x.device
            self._w1 = self._w1.to(dev)
            self._b1 = self._b1.to(dev)
            self._w2 = self._w2.to(dev)
            self._b2 = self._b2.to(dev)
            self._init = True
        K = self.kernel_size
        Cin = self.in_channels
        Cout = self.out_channels
        Wlen = x.size(-1)
        x1 = F.conv1d(x, self._w1, self._b1, stride=1, padding=self.padding, groups=1)
        x1 = x1.permute(0, 2, 1).contiguous()  # (B, Wlen, Cout)
        x2 = self._conv(x1, self._w2, self._b2, Cout, Cout, K, Wlen, Wlen, 16)
        return x2.permute(0, 2, 1)  # (B, Cout, Wlen)
