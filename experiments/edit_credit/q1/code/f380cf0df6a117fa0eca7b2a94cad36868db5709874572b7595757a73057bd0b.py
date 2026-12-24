import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow2_up(v):
    r = 1
    while r < v:
        r *= 2
    return r


@triton.jit
def _conv1d_dot(
    X, W, B, OUT,
    batch_size, in_ch, out_ch, width,
    P,
    K: tl.constexpr,
    IN_CH_P: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_OC: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_oc = tl.program_id(2)

    n0 = pid_n * BLOCK_W
    oc0 = pid_oc * BLOCK_OC

    offs_n = n0 + tl.arange(0, BLOCK_W)
    offs_oc = oc0 + tl.arange(0, BLOCK_OC)
    offs_k = tl.arange(0, K)
    offs_ip = tl.arange(0, IN_CH_P)
    offs_ic = tl.arange(0, in_ch)

    # XP[ic, w] = x[b, ic, n] for w=n0..n0+BW-1 ; zero-padded over in-channels
    src = offs_k[:, None] + offs_n[None, :] - P              # [K, BW]
    xp = tl.zeros((IN_CH_P, BLOCK_W), dtype=tl.float32)
    for ic in range(in_ch):
        val = tl.load(X + (pid_b * in_ch + ic) * width + src,
                      mask=(src >= 0) & (src < width), other=0.0)   # [K, BW]
        xp = tl.where(offs_ip[:, None] == ic, val[None, :], xp)

    # A[ip, oc] = w[oc0+j, ip, k]
    a = tl.load(W + offs_oc[None, :] * (in_ch * K) + offs_ip[:, None] * K + offs_k,
                mask=(offs_oc[None, :] < out_ch) & (offs_ip[:, None] < in_ch),
                other=0.0)                                   # [IN_CH_P, BLOCK_OC]

    acc = tl.dot(xp, a)                                      # [BLOCK_W, BLOCK_OC]

    bias = tl.load(B + offs_oc)
    acc += bias[None, :]

    optr = OUT + (pid_b * out_ch + offs_oc[None, :]) * width + offs_n[:, None]
    omask = (offs_oc[None, :] < out_ch) & (offs_n[:, None] < width)
    tl.store(optr, acc, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size,
                                   stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size,
                                stride=stride, padding=padding)
        self.transpose_dim = transpose_dim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.K = kernel_size
        self.P = padding

    def _run(self, x):
        device = x.device
        batch_size = x.shape[0]
        in_ch = self.in_channels
        out_ch = self.out_channels
        K = self.K
        P = self.P

        x = torch.transpose(x, 1, self.transpose_dim)
        width = x.shape[2]

        w1 = self.transpose.weight
        b1 = self.transpose.bias
        w2 = self.conv1d.weight
        b2 = self.conv1d.bias

        BLOCK_W = 16
        BLOCK_OC = 8
        in_ch_p = 1
        while in_ch_p < in_ch:
            in_ch_p *= 2
        out_ch_p = 1
        while out_ch_p < out_ch:
            out_ch_p *= 2

        n_width_tiles = (width + BLOCK_W - 1) // BLOCK_W
        n_oc_tiles = (out_ch + BLOCK_OC - 1) // BLOCK_OC
        grid = (batch_size, n_width_tiles, n_oc_tiles)

        y1 = torch.empty((batch_size, out_ch, width), device=device, dtype=x.dtype)
        _conv1d_dot[grid](
            x, w1, b1, y1,
            batch_size, in_ch, out_ch, width,
            P,
            K=K, IN_CH_P=in_ch_p, BLOCK_W=BLOCK_W, BLOCK_OC=BLOCK_OC,
        )

        y2 = torch.empty((batch_size, out_ch, width), device=device, dtype=x.dtype)
        _conv1d_dot[grid](
            y1, w2, b2, y2,
            batch_size, out_ch, out_ch, width,
            P,
            K=K, IN_CH_P=out_ch_p, BLOCK_W=BLOCK_W, BLOCK_OC=BLOCK_OC,
        )
        return y2

    def forward(self, x):
        return self._run(x)
