import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_fwd(X, W, BIAS, C,
                Cin: tl.constexpr, Cout: tl.constexpr, Wlen, L, P: tl.constexpr,
                K: tl.constexpr, KP: tl.constexpr, BC: tl.constexpr, ROW_IS_C: tl.constexpr):
    pid_w = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_b = tl.program_id(2)
    b = pid_b
    w = pid_w
    outc = pid_co * BC + tl.arange(0, BC)
    offs_k = tl.arange(0, KP)
    offs_c = tl.arange(0, Cin)
    cmask = offs_c < Cin
    kmask = offs_k < K
    kmask3 = kmask[:, None, None]
    cmask3 = cmask[None, :, None]
    omask = outc < Cout
    acc = tl.zeros((BC,), dtype=X.dtype.element_ty)
    for cb in range(0, Cin, BC):
        offs_cb = cb + tl.arange(0, BC)
        cmaskb = offs_cb < Cin
        cmaskb3 = cmaskb[None, :, None]
        if ROW_IS_C:
            x = tl.load(X + (b * Cout + offs_cb[None, :, None]) * L + (w - P + offs_k[:, None, None]),
                        mask=kmask3 & cmaskb3, other=0.0)  # (KP,BC,1)
        else:
            x = tl.load(X + (b * Wlen + w) * Cin + offs_cb[None, :, None]
                        + (offs_k[:, None, None] - P),
                        mask=kmask3 & cmaskb3, other=0.0)  # (KP,BC,1)
        x = x * (w - P + offs_k[:, None, None] >= 0)
        x = x * (w - P + offs_k[:, None, None] < L)
        wb = tl.load(W + offs_cb[:, None, :] * K + offs_k[None, :, None],
                     mask=cmaskb3 & kmask3, other=0.0)  # (BC,KP,1)
        acc += tl.sum(x * wb, 0)  # (BC,1) -> (BC,)
    bias = tl.load(BIAS + outc, mask=omask, other=0.0)
    acc += bias
    tl.store(C + (b * Cout + outc) * L + w, acc, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.transpose_dim = transpose_dim
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size,
                                   stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size,
                                stride=stride, padding=padding)
        self._w1 = self.transpose.weight.detach()
        self._b1 = self.transpose.bias.detach()
        self._w2 = self.conv1d.weight.detach()
        self._b2 = self.conv1d.bias.detach()
        self._init = False

    def _conv(self, X, W, B, Cin, Cout, K, Wlen, L, P, dev, dt, row_is_c):
        KP = 8
        BC = 32
        C = torch.empty((X.size(0), Cout, L), device=dev, dtype=dt)
        _conv1d_fwd[(Wlen, triton.cdiv(Cout, BC), X.size(0))](
            X, W, B, C, Cin=Cin, Cout=Cout, Wlen=Wlen, L=L, P=P, K=K, KP=KP,
            BC=BC, ROW_IS_C=row_is_c)
        return C

    def forward(self, x):
        if not self._init:
            dev = x.device
            self._w1 = self._w1.to(dev)
            self._b1 = self._b1.to(dev)
            self._w2 = self._w2.to(dev)
            self._b2 = self._b2.to(dev)
            self._init = True
        K = self.kernel_size
        P = self.padding
        Cin = self.in_channels
        Cout = self.out_channels
        Wlen = x.size(-1)
        L = Wlen
        x1 = self._conv(x, self._w1, self._b1, Cin, Cout, K, Wlen, L, P, x.device, x.dtype, False)
        x2 = self._conv(x1, self._w2, self._b2, Cout, Cout, K, Wlen, L, P, x.device, x.dtype, True)
        return x2.permute(0, 2, 1)
