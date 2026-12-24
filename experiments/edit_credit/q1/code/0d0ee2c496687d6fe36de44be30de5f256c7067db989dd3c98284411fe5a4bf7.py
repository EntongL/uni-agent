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
def _conv1d_k(
    x_ptr, w_ptr, b_ptr, out_ptr,
    IC, OC, K, Wlen,
    stride, pad, dil, has_bias,
    BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr, K2: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)

    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    k = tl.arange(0, K2)
    i = tl.arange(0, IC)

    t_mask = (t >= 0) & (t < Wlen)
    c_mask = c < OC
    k_mask = k < K
    i_mask = i < IC

    # input positions p = t + k*dil - pad ; x[b, i, p]  -> x3[t, k, i]
    p = t[:, None, None] + k[None, :, None] * dil - pad
    x_off = p * IC + i[None, None, :]
    p_mask = (p >= 0) & (p < Wlen) & k_mask[None, :, None] & i_mask[None, None, :]
    x3 = tl.load(x_ptr + x_off, mask=p_mask, other=0.0)  # [T, K2, IC]

    # weight loaded with KNOWN-IC strides (immune to NCHW/strided layout):
    # w[c, i, k] at c*(IC*K) + i*K + k  -> w3[c, k, i]
    w3 = tl.load(w_ptr + c[:, None, None] * (IC * K) + k[None, :, None] * IC + i[None, None, :],
                 mask=c_mask[:, None, None] & k_mask[None, :, None] & i_mask[None, None, :],
                 other=0.0)  # [C, K2, IC]

    # broadcast to [T, C, K, IC]; reduce over K (axis 2) then IC (axis 3)
    acc = tl.sum(x3[:, None, :, :] * w3[None, :, :, :], axis=2)  # [T, C, IC]
    acc = tl.sum(acc, axis=2)                                    # [T, C]

    if has_bias:
        bias = tl.load(b_ptr + c, mask=c_mask, other=0.0)
        acc += bias[None, :]

    optr = out_ptr + t[:, None] * (OC * Wlen) + c[None, :] * Wlen
    tl.store(optr, acc, mask=t_mask[:, None] & c_mask[None, :])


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

        bias_t = self.bias if self.has_bias else torch.zeros(1, device=x.device, dtype=x.dtype)

        BLOCK_T = 32
        BLOCK_C = 16
        K2 = _pow2_atleast(K)
        n_tiles = triton.cdiv(out_len, BLOCK_T)
        c_tiles = triton.cdiv(OC, BLOCK_C)
        _conv1d_k[(n_tiles, c_tiles)](
            x, self.weight, bias_t, out,
            IC, OC, K, Wlen,
            stride, pad, dil, 1 if self.has_bias else 0,
            BLOCK_T=BLOCK_T, BLOCK_C=BLOCK_C, K2=K2,
        )
        return out
