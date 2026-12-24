import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    X, W, B, OUT,
    batch_size, in_ch, out_ch, width,
    P,
    K: tl.constexpr,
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

    # acc[oc, ic] : vector dot over the K taps (small K-sum per output)
    acc = tl.zeros((BLOCK_OC, in_ch), dtype=tl.float32)
    for ic in range(in_ch):
        # X[batch, ic, :]: row over width
        xrow = X + (pid_b * in_ch + ic) * width
        for kk in tl.static_range(K):
            src = offs_n - P + kk
            xcol = tl.load(xrow + src, mask=(src >= 0) & (src < width), other=0.0)
            wcol = tl.load(W + offs_oc * (in_ch * K) + ic * K + kk)
            acc[:, ic] += xcol[None, :] * wcol[:, None]

    # collapse the in_ch channels
    total = tl.zeros((BLOCK_OC, BLOCK_W), dtype=tl.float32)
    for ic in range(in_ch):
        total += acc[:, ic]

    bias = tl.load(B + offs_oc)
    total += bias[:, None]

    optr = OUT + (pid_b * out_ch + offs_oc[:, None]) * width + offs_n[None, :]
    omask = (offs_oc[:, None] < out_ch) & (offs_n[None, :] < width)
    tl.store(optr, total, mask=omask)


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
        n_width_tiles = (width + BLOCK_W - 1) // BLOCK_W
        n_oc_tiles = (out_ch + BLOCK_OC - 1) // BLOCK_OC
        grid = (batch_size, n_width_tiles, n_oc_tiles)

        y1 = torch.empty((batch_size, out_ch, width), device=device, dtype=x.dtype)
        _conv1d_kernel[grid](
            x, w1, b1, y1,
            batch_size, in_ch, out_ch, width,
            P,
            K=K, BLOCK_W=BLOCK_W, BLOCK_OC=BLOCK_OC,
        )

        # second conv: in_ch == out_ch
        y2 = torch.empty((batch_size, out_ch, width), device=device, dtype=x.dtype)
        _conv1d_kernel[grid](
            y1, w2, b2, y2,
            batch_size, out_ch, out_ch, width,
            P,
            K=K, BLOCK_W=BLOCK_W, BLOCK_OC=BLOCK_OC,
        )
        return y2

    def forward(self, x):
        return self._run(x)
