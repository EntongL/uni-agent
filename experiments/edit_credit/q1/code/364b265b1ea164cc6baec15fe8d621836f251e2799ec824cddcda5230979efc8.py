import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_dot_kernel(
    x_ptr,          # [N, C_in, L]
    w_ptr,          # [C_out, C_in, K]
    b_ptr,          # [C_out]
    out_ptr,        # [N, C_out, L_out]
    N, L, C_out, L_out,
    S, D, P,
    C_in: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,        # C_in * K, padded to M (power of 2, >= 16)
    BLOCK_L: tl.constexpr,  # >= 16
    HAS_BIAS: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_o = tl.program_id(1)
    pid_l = tl.program_id(2)

    l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)   # [BLOCK_L]
    l_mask = l_offs < L_out
    m_offs = tl.arange(0, M)                            # [M]

    # Decompose m -> (c, k): c = m // K, k = m % K
    c = m_offs // K
    k = m_offs % K
    m_valid = m_offs < (C_in * K)

    # A'[l, m] = x[n, c, l*S + k*D - P]  (transposed input window)
    # index of input position for output l, tap (c, k)
    ip = l_offs[:, None] * S + k[None, :] * D - P       # [BLOCK_L, M]
    a_mask = l_mask[:, None] & m_valid[None, :] & (ip >= 0) & (ip < L)
    a_idx = (pid_n * C_in + c[None, :]) * L + ip        # [BLOCK_L, M]
    a = tl.load(x_ptr + a_idx, mask=a_mask, other=0.0)  # [BLOCK_L, M]

    # B'[m, j] = w[o, c, k] at j==0, else 0
    w_scalar = tl.load(w_ptr + (pid_o * C_in + c) * K + k, mask=m_valid, other=0.0)  # [M]
    j_offs = tl.arange(0, 16)
    b = tl.where(j_offs[None, :] == 0, w_scalar[:, None], 0.0)  # [M, 16]

    # C'[l, j] = sum_m A'[l,m] * B'[m,j];  take j==0 column = conv result
    c_acc = tl.dot(a, b)                                  # [BLOCK_L, 16]
    # C'[l, 0] = sum_m a[l,m]*b[m,0] = sum_{c,k} x[n,c,ip]*w[o,c,k]
    conv = tl.sum(tl.where(j_offs[None, :] == 0, c_acc, 0.0), axis=1)  # [BLOCK_L]

    if HAS_BIAS:
        conv += tl.load(b_ptr + pid_o)

    out_idx = (pid_n * C_out + pid_o) * L_out + l_offs
    tl.store(out_ptr + out_idx, conv, mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.has_bias = bias
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias', None)
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if bias:
            fan_in = in_channels * kernel_size
            bound = 1.0 / (fan_in ** 0.5)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        N, C_in, L = x.shape
        K = self.kernel_size
        C_out = self.out_channels
        S = self.stride
        P = self.padding
        D = self.dilation

        L_out = (L + 2 * P - D * (K - 1) - 1) // S + 1

        w = self.weight
        b = self.bias
        out = torch.empty((N, C_out, L_out), device=x.device, dtype=x.dtype)

        M = max(16, triton.next_power_of_2(C_in * K))
        BLOCK_L = 64

        grid = (N, C_out, triton.cdiv(L_out, BLOCK_L))
        _conv1d_dot_kernel[grid](
            x, w, b, out,
            N, L, C_out, L_out,
            S, D, P,
            C_in=C_in, K=K, M=M,
            BLOCK_L=BLOCK_L,
            HAS_BIAS=(b is not None),
        )
        return out
