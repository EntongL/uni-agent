import torch
import torch.nn as nn
import triton
import triton.language as tl


def _pow2_atleast(n):
    p = 1
    while p < n:
        p *= 2
    return p


@triton.jit
def _conv1d_dot_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    IC, OC, K, Wlen, out_len,
    stride, pad, dil,
    has_bias: tl.constexpr,
    K2: tl.constexpr, OCP: tl.constexpr, BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_b = tl.program_id(1)

    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)          # [T]
    c = tl.arange(0, OCP)                                # [OCP]
    i = tl.arange(0, IC)                                 # [IC]
    k = tl.arange(0, K2)                                 # [K2]
    t_mask = t < out_len

    # ---- im2col input tile  A[t, r] = x[b, i, t + k*dil - pad], r = k*IC + i ----
    p = t[:, None, None] + k[None, :, None] * dil - pad  # [T, K2, IC]
    a_off = (pid_b * IC * Wlen + i[None, None, :] * Wlen + p)
    a_ok = (p >= 0) & (p < Wlen) & (k < K)[None, :, None] & (i < IC)[None, None, :]
    A = tl.load(x_ptr + a_off)
    A = tl.where(a_ok, A, 0.0)
    A = tl.reshape(A, (BLOCK_T, K2 * IC))                # [T, R]

    # ---- weight tile  B[c, r] = w[c, i, k], r = k*IC + i (matches A) ----
    b_off = c[:, None, None] * (IC * K) + i[None, :, None] * K + k[None, None, :]
    b_ok = (c < OC)[:, None, None] & (i < IC)[None, :, None] & (k < K)[None, None, :]
    B = tl.load(w_ptr + b_off)
    B = tl.where(b_ok, B, 0.0)
    B = tl.reshape(B, (OCP, K2 * IC))                    # [OCP, R]

    # ---- conv as GEMM  y[t, c] = sum_r A[t, r] * B[c, r] ----
    acc = tl.dot(A, tl.trans(B), out_dtype=x_ptr.dtype.element_ty)

    # ---- bias  (broadcast add; masked-out rows carry no value) ----
    if has_bias:
        bias = tl.load(b_ptr + c)                        # [OCP]
        acc = acc + bias[None, :]                        # [T, OCP]

    # ---- store out[b, c, t]  (masked: no out-of-bounds writes) ----
    out_off = ((pid_b * OC + c[None, :]) * out_len + t[:, None])
    out_mask = t_mask[:, None] & (c < OC)[None, :]
    tl.store(out_ptr + out_off, acc, mask=out_mask)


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
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None

    def forward(self, x):
        IC = self.in_channels
        OC = self.out_channels
        K = self.kernel_size
        stride, pad, dil = self.stride, self.padding, self.dilation
        Bsz, _, Wlen = x.shape

        out_len = (Wlen + 2 * pad - dil * (K - 1) - 1) // stride + 1
        out = torch.empty(Bsz, OC, out_len, device=x.device, dtype=x.dtype)

        b_param = self.bias if self.has_bias else x
        BLOCK_T = 32
        K2 = _pow2_atleast(K)
        OCP = _pow2_atleast(OC)
        n_tiles = triton.cdiv(out_len, BLOCK_T)
        _conv1d_dot_kernel[(n_tiles, Bsz)](
            x, self.weight, b_param, out,
            IC, OC, K, Wlen, out_len,
            stride, pad, dil,
            has_bias=1 if self.has_bias else 0,
            K2=K2, OCP=OCP, BLOCK_T=BLOCK_T,
        )
        return out
