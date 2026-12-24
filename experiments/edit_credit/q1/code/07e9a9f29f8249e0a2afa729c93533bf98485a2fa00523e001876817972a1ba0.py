import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# conv1d (valid, stride 1, no pad) as a GEMM using tl.dot for fp32-accurate
# accumulation.  out[b, n, o] = sum_{c,k} x[b, c, o+k] * w[n, c, k] + bias[n]
#
# For a fixed batch b we build:
#   A[m, j] = x[b, c, o0 + j + k]   where m = c*K + k   (m in [0, C*K), else 0)
#   B[n, m] = w[n, c, k]            where m = c*K + k   (m in [0, C*K), else 0)
#   C[n, j] = sum_m B[n, m] * A[m, j]  =  out conv term for o = o0 + j
# tl.dot(B [N, M], A [M, JT]) -> [N, JT].  M padded to a power of two.
@triton.jit
def _conv1d_ge_dot_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C, K, L, LO, N,
    M,                 # padded C*K (power of two)
    K2,                # real C*K = C*K (for validity mask)
    N_T: tl.constexpr,
    JT: tl.constexpr,
    MT: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_o = tl.program_id(1)
    o0 = pid_o * JT

    offs_n = tl.arange(0, N_T)          # [N_T]
    offs_m = tl.arange(0, MT)           # [MT]
    offs_j = tl.arange(0, JT)           # [JT]

    n_mask = offs_n < N
    m_real = offs_m < K2                # m < C*K
    j_valid = (o0 + offs_j) < LO

    # c = m // K, k = m % K
    mc = offs_m // K
    mk = offs_m - mc * K

    # ---- load B[n, m] = w[n, c, k] ----
    # w flat index: n*(C*K) + c*K + k = n*(C*K) + m   (since m = c*K + k)
    b_addr = offs_n[:, None] * K2 + offs_m[None, :]
    b_mask = n_mask[:, None] & m_real[None, :]
    B = tl.load(w_ptr + b_addr, mask=b_mask, other=0.0)          # [N_T, MT]

    # ---- load A[m, j] = x[b, c, o0 + j + k] ----
    # x flat index for batch b: c*L + (o0 + j + k)
    a_col = mc * L + mk                        # [MT]
    a_addr = a_col[:, None] + (o0 + offs_j)[None, :]             # [MT, JT]
    a_mask = m_real[:, None] & j_valid[None, :]
    xb = x_ptr + pid_b * (C * L)
    A = tl.load(xb + a_addr, mask=a_mask, other=0.0)             # [MT, JT]

    # ---- C[n, j] = sum_m B[n,m] * A[m,j] ----
    Cmat = tl.dot(B, A)                                          # [N_T, JT] fp32-acc

    bv = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)         # [N_T]
    Cmat = Cmat + bv[:, None]

    ge = Cmat >= 0.0                                              # [N_T, JT]
    out_addr = (pid_b * N + offs_n)[:, None] * LO + (o0 + offs_j)[None, :]  # [N_T, JT]
    omask = n_mask[:, None] & j_valid[None, :]                    # [N_T, JT]
    tl.store(out_ptr + out_addr, ge, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv1d_weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.randn(bias_shape))
        self.C = in_channels
        self.K = kernel_size
        self.N = out_channels

    def forward(self, x):
        B, C, L = x.shape
        N = self.N
        K = self.K
        LO = L - K + 1

        CK = C * K
        MT = triton.next_power_of_2(CK)
        N_T = triton.next_power_of_2(N)
        JT = 64

        out = torch.empty((B, N, LO), device=x.device, dtype=torch.bool)

        grid = (B, triton.cdiv(LO, JT))
        _conv1d_ge_dot_kernel[grid](
            x, self.conv1d_weights, self.conv1d_bias, out,
            C, K, L, LO, N,
            MT, CK,
            N_T=N_T, JT=JT, MT=MT,
        )
        return out
