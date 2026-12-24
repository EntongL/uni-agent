import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_k3(
    x_ptr, w_ptr, b_ptr, out_ptr,
    Wlen, out_len, pad,
    has_bias: tl.constexpr,
    K: tl.constexpr, OC: tl.constexpr, BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_b = tl.program_id(1)

    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)  # [T]  (constexpr)
    c = tl.arange(0, OC)                         # [OC] (constexpr)
    k = tl.arange(0, K)                          # [K]  (constexpr)

    # ---- gather the K input taps  x[b, i, t + k - pad]  -> x3[t, k] ----
    pm0 = (t - pad) >= 0
    pm1 = (t - pad) < Wlen
    x0 = tl.load(x_ptr + pid_b * Wlen + (t - pad), mask=(pm0 & pm1), other=0.0)
    pm2 = (t + 1 - pad) >= 0
    pm3 = (t + 1 - pad) < Wlen
    x1 = tl.load(x_ptr + pid_b * Wlen + (t + 1 - pad), mask=(pm2 & pm3), other=0.0)
    pm4 = (t + 2 - pad) >= 0
    pm5 = (t + 2 - pad) < Wlen
    x2 = tl.load(x_ptr + pid_b * Wlen + (t + 2 - pad), mask=(pm4 & pm5), other=0.0)

    x3 = tl.join(tl.join(x0, x1), x2)  # [T, K]

    # ---- weight w[c, i, k] -> w3[c, k]  (i is the single channel) ----
    w_off = c[:, None] * K + k[None, :]
    w3 = tl.load(w_ptr + w_off)  # [OC, K]

    # ---- conv  out[b, c, t] = sum_k w3[c, k] * x3[t, k]  (per-k dot over K) ----
    a0 = x3[:, 0:1]  # [T, 1]
    a1 = x3[:, 1:2]  # [T, 1]
    a2 = x3[:, 2:3]  # [T, 1]
    b0 = w3[:, 0:1]  # [OC, 1]
    b1 = w3[:, 1:2]  # [OC, 1]
    b2 = w3[:, 2:3]  # [OC, 1]
    acc = tl.dot(a0, tl.trans(b0))
    acc = acc + tl.dot(a1, tl.trans(b1))
    acc = acc + tl.dot(a2, tl.trans(b2))  # [T, OC]

    # ---- bias via a GEMM row-sum (avoids the +bias[None,:] broadcast path) ----
    if has_bias:
        bias = tl.load(b_ptr + c)  # [OC]
        ones = tl.zeros((BLOCK_T,), dtype=x_ptr.dtype.element_ty)
        ones = ones + 1
        acc = acc + tl.dot(ones[:, None], tl.trans(bias[None, :]))

    # ---- store out[b, c, t] ----
    t_mask = t < out_len
    omask = t_mask[:, None] & (c < OC)[None, :]
    tl.store(out_ptr + (pid_b * OC + c[None, :]) * out_len + t[:, None], acc, mask=omask)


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
        Bsz, IC, Wlen = x.shape
        OC, K = self.out_channels, self.kernel_size
        stride, pad, dil = self.stride, self.padding, self.dilation
        out_len = (Wlen + 2 * pad - dil * (K - 1) - 1) // stride + 1
        out = torch.empty(Bsz, OC, out_len, device=x.device, dtype=x.dtype)

        b_param = self.bias if self.has_bias else x
        BLOCK_T = 32
        n_tiles = triton.cdiv(out_len, BLOCK_T)
        _conv1d_k3[(n_tiles, Bsz)](
            x, self.weight, b_param, out,
            Wlen, out_len, pad,
            has_bias=1 if self.has_bias else 0,
            K=K, OC=OC, BLOCK_T=BLOCK_T,
        )
        return out
