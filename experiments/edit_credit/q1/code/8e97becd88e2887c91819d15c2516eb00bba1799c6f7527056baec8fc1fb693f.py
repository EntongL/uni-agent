import torch
import torch.nn as nn
import triton
import triton.language as tl


# conv2d (NCHW, 1x1 spatial) == conv1d.  Weight stored (C_out, C_in, K) row-major.
# Broadcast-free im2col GEMM, valid for any K (>=1) and any BK (>=K, power of 2):
# loop over input channels c; A-row r = x[b, c, w*S - P + r]  (real position, no
# k-collapse); B-col c, B[r, c] = w[n, c, r].  acc[m, n] += sum_{c, r} A[m, r] B[r, c].
@triton.jit
def _conv2d_fwd(x_ptr, w_ptr, b_ptr, y_ptr,
                B, C_in, C_out, K, S, P, W, Wp,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m = pid_m * BM + tl.arange(0, BM)
    n = pid_n * BN + tl.arange(0, BN)
    m_ok = m < B * Wp
    b = m // Wp
    w = m % Wp
    w_start = w * S - P
    n_ok = n < C_out
    r = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), tl.float32)
    for c in range(0, C_in):
        pos = w_start + r
        pos_ok = (pos >= 0) & (pos < W)
        a = tl.load(x_ptr + (b[:, None] * C_in + c) * W + pos[None, :],
                    mask=m_ok[:, None] & pos_ok[None, :], other=0.0)
        wv = tl.load(w_ptr + n[None, :] * C_in * K + c * K + r[:, None],
                     mask=(r[:, None] < K) & n_ok[None, :], other=0.0)
        acc = tl.dot(a, wv, acc)
    bias = tl.load(b_ptr + n, mask=n_ok, other=0.0)
    acc = acc + bias[None, :]
    tl.store(y_ptr + m[:, None] * C_out + n[None, :], acc,
             mask=m_ok[:, None] & n_ok[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size,
                                   stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size,
                                stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        x = torch.transpose(x, 1, self.transpose_dim).contiguous()
        B, C_in, W = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        Wp = (W + 2 * P - K) // S + 1
        C_out = self.out_channels
        BM, BN, BK = 64, 64, 64

        y1 = torch.empty((B, C_out, Wp), dtype=x.dtype, device=x.device)
        _conv2d_fwd[(triton.cdiv(B * Wp, BM), triton.cdiv(C_out, BN))](
            x, self.transpose.weight, self.transpose.bias, y1,
            B, C_in, C_out, K, S, P, W, Wp, BM=BM, BN=BN, BK=BK)

        y2 = torch.empty((B, C_out, Wp), dtype=x.dtype, device=x.device)
        _conv2d_fwd[(triton.cdiv(B * Wp, BM), triton.cdiv(C_out, BN))](
            y1, self.conv1d.weight, self.conv1d.bias, y2,
            B, C_out, C_out, K, S, P, Wp, Wp, BM=BM, BN=BN, BK=BK)
        return y2
