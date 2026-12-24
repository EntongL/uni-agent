import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv_relu_kernel(X, W, B, OUT,
                        C, H, Wd, OH, OW,
                        KS, SS, PP, OPAD,
                        BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m0 = pid_m * BM
    m0 = tl.max_contiguous(tl.multiple_of(m0, BM), BM)
    n0 = pid_n * BN
    n0 = tl.max_contiguous(tl.multiple_of(n0, BN), BN)

    # input (h, w) coordinates for this tile: (BN, KS)
    x = n0 * Wd + tl.arange(0, BN)[:, None] * Wd + tl.arange(0, KS)[None, :]
    xs = x * SS - PP + OPAD
    xs_in = (xs >= 0) & (xs < H * Wd)

    # weight channel offsets (KS, KS)
    ci = tl.arange(0, KS)[:, None]
    cj = tl.arange(0, KS)[None, :]
    c = ci + cj
    c_in = (c >= 0) & (c < KS * KS)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for ic in range(0, C):
        for oc in range(0, 16):
            xt = tl.load(X + (m0 + tl.arange(0, BM))[None, :] * (C * H * Wd)
                         + ic * (H * Wd) + x,
                         mask=xs_in, other=0.0)
            wt = tl.load(W + (oc * C + ic) * (KS * KS) + c,
                         mask=c_in, other=0.0)
            acc += tl.sum(xt * wt[None, :, :], axis=2)

    b = tl.load(B + tl.arange(0, 16))
    acc += b[:, None]
    acc = tl.maximum(acc, 0.0)

    out_off = (m0 + tl.arange(0, BM))[:, None] * (OH * OW) + n0 * OW + tl.arange(0, BN)[None, :]
    tl.store(OUT + out_off, acc)


@triton.jit
def _maxpool_kernel(A, OUT,
                    C, OH, OW, OH2, OW2,
                    BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m0 = pid_m * BM
    m0 = tl.max_contiguous(tl.multiple_of(m0, BM), BM)
    n0 = pid_n * BN
    n0 = tl.max_contiguous(tl.multiple_of(n0, BN), BN)

    a0 = n0 * OW + tl.arange(0, BN)
    a1 = a0 + OW
    b0 = a0 + OW2
    b1 = a1 + OW2

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for ic in range(0, C):
        base = ic * (OH * OW)
        mrow = (m0 + tl.arange(0, BM))[:, None] * (OH * OW)
        v00 = tl.load(A + base + mrow + a0[None, :])
        v10 = tl.load(A + base + mrow + a1[None, :])
        v01 = tl.load(A + base + mrow + b0[None, :])
        v11 = tl.load(A + base + mrow + b1[None, :])
        acc = tl.maximum(tl.maximum(v00, v10), tl.maximum(v01, v11))

    out_off = (m0 + tl.arange(0, BM))[:, None] * (OH2 * OW2) + n0 * OW2 + tl.arange(0, BN)[None, :]
    tl.store(OUT + out_off, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = bias
        self._build_params()

    def _build_params(self):
        C = self.in_channels
        OC = self.out_channels
        KS = self.kernel_size
        SS = self.stride
        PP = self.padding
        OPAD = self.output_padding
        H = 32
        Wd = 32
        OH = (H - 1) * SS - 2 * PP + OPAD + KS
        OW = (Wd - 1) * SS - 2 * PP + OPAD + KS
        OH2 = OH // 2
        OW2 = OW // 2

        self.C = C
        self.OC = OC
        self.KS = KS
        self.SS = SS
        self.PP = PP
        self.OPAD = OPAD
        self.H = H
        self.Wd = Wd
        self.OH = OH
        self.OW = OW
        self.OH2 = OH2
        self.OW2 = OW2

        self.register_buffer('W', torch.zeros(OC, C, KS, KS, dtype=torch.float32))
        self.register_buffer('B', torch.zeros(OC, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        C, H, Wd, OH, OW, OH2, OW2 = (self.C, self.H, self.Wd, self.OH, self.OW, self.OH2, self.OW2)
        KS, SS, PP, OPAD = self.KS, self.SS, self.PP, self.OPAD

        dev = x.device
        buf = x.transpose(1, 2).reshape(1, C, H * Wd).view(1, C, H, Wd)

        BM, BN = 16, 16
        deconv = torch.empty(B, self.OC, OH, OW, dtype=x.dtype, device=dev)
        pool = torch.empty(B, self.OC, OH2, OW2, dtype=x.dtype, device=dev)

        for b in range(B):
            _deconv_relu_kernel[(self.OC // BM, OH // BN)](
                buf, self.W, self.B, deconv[b],
                C, H, Wd, OH, OW, KS, SS, PP, OPAD,
                BM=BM, BN=BN, num_warps=4)
            _maxpool_kernel[(self.OC // BM, OH2 // BN)](
                deconv[b], pool[b],
                C, OH, OW, OH2, OW2,
                BM=BM, BN=BN, num_warps=4)
        return pool
