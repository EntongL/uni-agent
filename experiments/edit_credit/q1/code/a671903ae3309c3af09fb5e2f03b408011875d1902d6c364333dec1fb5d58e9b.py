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
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    Bsz, IC, OC, K, Wlen, out_len,
    stride, pad, dil,
    has_bias: tl.constexpr,
    K2: tl.constexpr, OCP: tl.constexpr, BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_b = tl.program_id(1)

    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t < out_len
    c = tl.arange(0, OCP)
    i = tl.arange(0, IC)
    k = tl.arange(0, K2)

    # ---- input: gather x[b, i, p] over t,k,i (single pass, no batch loop) ----
    # p = t + k*dil - pad ; in = (b, i, p) ; in3[t,k,i] = x[b,i,p]
    p = t[:, None, None] + k[None, :, None] * dil - pad
    in_off = (pid_b * IC * Wlen + i[None, None, :] * Wlen + p)
    in_mask = (p >= 0) & (p < Wlen) & (k < K)[None, :, None] & (i < IC)[None, None, :]
    in3 = tl.load(x_ptr + in_off, mask=in_mask, other=0.0)  # [T, K2, IC]

    # ---- weight: w[c, i, k] (OC-major) -> w3[c, k, i] ----
    w_off = c[:, None, None] * (IC * K) + i[None, :, None] * K + k[None, None, :]
    w_mask = (c < OC)[:, None, None] & (i < IC)[None, :, None] & (k < K)[None, None, :]
    w3 = tl.load(w_ptr + w_off, mask=w_mask, other=0.0)  # [OCP, K2, IC]

    # ---- bias: bias[c] ----
    if has_bias:
        bias = tl.load(b_ptr + c, mask=(c < OC), other=0.0)  # [OCP]
    else:
        bias = tl.zeros((OCP,), dtype=x_ptr.dtype.element_ty)

    # ---- conv: out[b, c, t] = sum_i,k w3[c,k,i] * in3[t,k,i] + bias[c] ----
    # reduce K -> [T, OCP, IC] ; reduce IC -> [T, OCP]
    y = tl.sum(in3[:, :, None, :] * w3[None, :, :, :], axis=1)  # [T, OCP, IC]
    y = tl.sum(y, axis=2)                                        # [T, OCP]
    y = y + bias[None, :]                                        # [T, OCP]

    # ---- store out[b, c, t] ----
    out_off = ((pid_b * OC + c[None, :]) * out_len + t[:, None])
    out_mask = t_mask[:, None] & (c < OC)[None, :]
    tl.store(out_ptr + out_off, y, mask=out_mask)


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
        _conv1d_kernel[(n_tiles, Bsz)](
            x, self.weight, b_param, out,
            Bsz, IC, OC, K, Wlen, out_len,
            stride, pad, dil,
            has_bias=1 if self.has_bias else 0,
            K2=K2, OCP=OCP, BLOCK_T=BLOCK_T,
        )
        return out
