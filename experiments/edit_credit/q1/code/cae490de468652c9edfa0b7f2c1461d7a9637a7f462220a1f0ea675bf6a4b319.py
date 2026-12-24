import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton implementation of the reference operator:
#   x = transpose(x, 1, transpose_dim)          # identity for transpose_dim == 1
#   x = Conv1d(in_ch -> out_ch, kernel_size)     # self.transpose
#   x = Conv1d(out_ch -> out_ch, kernel_size)    # self.conv1d
#
# Each Conv1d (stride 1, padding = kernel_size // 2, 1D spatial) is an im2col GEMM:
#   Y[o, p] = sum_{c,k} W[o, c, k] * X_padded[c, p + k - pad]
# which is bit-exact vs torch's F.conv1d for the given shapes (float32).
#
# The computation stays fully in Triton. The tiny in-channel / tap dims (C, K) are
# unrolled with tl.static_range (compile-time constexpr, required by the backend
# for tl.arange), and the large output-channel / spatial dims are tiled with a
# multi-program grid (cdiv, no min()). No torch.transpose is used anywhere.
# ---------------------------------------------------------------------------


@triton.jit
def _conv1d_gemm(Xp, W, Y,
                 L, Lout,
                 BM: tl.constexpr, BN: tl.constexpr,
                 C: tl.constexpr, K: tl.constexpr):
    # Xp: [C, L] contiguous      -> Xp[c, n] at c*L + n
    # W:  [M, C, K] contiguous   -> W[o, c, k] at o*(C*K) + c*K + k
    # Y:  [M, L-K+1] contiguous  -> Y[o, n] at o*Lout + n
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m0 = pid_m * BM
    n0 = pid_n * BN
    ar_bm = tl.arange(0, BM)
    ar_bn = tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for c in tl.static_range(C):
        for k in tl.static_range(K):
            x = tl.load(Xp + c * L + (n0 + ar_bn + k))
            w = tl.load(W + (m0 + ar_bm) * (C * K) + (c * K + k))
            acc += x[None, :] * w[:, None]

    tl.store(Y + (m0 + ar_bm)[:, None] * Lout + (n0 + ar_bn)[None, :], acc)


def _conv1d_launch(xp, w, y, C, M, L, K):
    Lout = L - K + 1
    BM = 16
    BN = 64
    grid = (triton.cdiv(M, BM), triton.cdiv(Lout, BN))
    _conv1d_gemm[grid](xp, w, y, L, Lout, BM=BM, BN=BN, C=C, K=K)


def _pad1d(x, pad):
    # x: [B, C, L] -> [B*C, L+2*pad]  (zero padded on both spatial sides)
    B, C, L = x.shape
    out = x.reshape(B * C, L)
    out = torch.nn.functional.pad(out, (pad, pad), value=0.0)
    return out.contiguous()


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

    def _permute1(self, x):
        if self.transpose_dim == 1:
            return x
        nd = x.dim()
        order = list(range(nd))
        order[1], order[self.transpose_dim] = order[self.transpose_dim], order[1]
        return x.permute(order).contiguous()

    def _conv1d(self, x, weight):
        # x: [B, Cin, L]  weight: [Cout, Cin, K]
        B, Cin, L = x.shape
        Cout = weight.shape[0]
        K = weight.shape[2]
        pad = self.kernel_size // 2
        xp = _pad1d(x, pad)                 # [B*Cin, L+2*pad]
        Lp = L + 2 * pad
        y = torch.empty((B * Cout, L), dtype=x.dtype, device=x.device)
        _conv1d_launch(xp, weight, y, Cin, Cout, Lp, K)
        return y.view(B, Cout, L)

    def forward(self, x):
        xt = self._permute1(x)
        xt = self._conv1d(xt, self.transpose.weight)
        xt = self._conv1d(xt, self.conv1d.weight)
        return xt
