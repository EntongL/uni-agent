import torch
import torch.nn as nn
import triton
import triton.language as tl


# conv2d (NCHW, 1x1 spatial) == conv1d.  Weight stored (C_out, C_in, K) in row-major.
# For each output n, the C_in*K slice w[n, :, :] is exactly contiguous (stride 1),
# so it can be loaded directly as the B tile of a GEMM.
#   out[b, n, w] = bias[n] + sum_{c,k} x[b, c, w*S - P + k] * w[n, c, k]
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

    acc = tl.zeros((BM, BN), tl.float32)
    for kc in range(0, C_in * K, BK):
        c = kc // K
        kb = kc % K
        kbase = tl.arange(0, BK)
        cidx = kc + (kbase // K)
        kidx = kbase % K
        wpos = w_start + kidx
        wmask = (wpos >= 0) & (wpos < W)
        amask = wmask & m_ok[:, None]
        a = tl.load(x_ptr + (b[:, None] * C_in + c) * W + wpos[None, :],
                    mask=amask, other=0.0)
        cmask = (cidx < C_in) & (kidx < K)
        wrow = cidx * K + kidx
        wv = tl.load(w_ptr + n[None, :] * C_in * K + wrow[:, None],
                     mask=cmask[:, None] & n_ok[None, :], other=0.0)
        acc = tl.dot(a, wv, acc)
    bias = tl.load(b_ptr + n, mask=n_ok, other=0.0)
    acc = acc + bias[None, :]
    tl.store(y_ptr + m[:, None] * C_out + n[None, :], acc,
             mask=m_ok[:, None] & n_ok[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.transpose_dim = transpose_dim

    def forward(self, x):
        x = torch.transpose(x, 1, self.transpose_dim).contiguous()
        B, C_in, W = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        Wp = (W + 2 * P - K) // S + 1

        C_out = self.out_channels
        y1 = torch.empty((B, C_out, Wp), dtype=x.dtype, device=x.device)
        BM, BN, BK = 64, 64, 32
        _conv2d_fwd[(triton.cdiv(B * Wp, BM), triton.cdiv(C_out, BN))](
            x, self.transpose.weight, self.transpose.bias, y1,
            B, C_in, C_out, K, S, P, W, Wp, BM=BM, BN=BN, BK=BK)

        y2 = torch.empty((B, C_out, Wp), dtype=x.dtype, device=x.device)
        _conv2d_fwd[(triton.cdiv(B * Wp, BM), triton.cdiv(C_out, BN))](
            y1, self.conv1d.weight, self.conv1d.bias, y2,
            B, C_out, C_out, K, S, P, Wp, Wp, BM=BM, BN=BN, BK=BK)
        return y2
