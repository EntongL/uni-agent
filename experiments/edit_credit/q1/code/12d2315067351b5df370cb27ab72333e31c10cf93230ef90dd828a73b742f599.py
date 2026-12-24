import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_k(
    x_ptr, w_ptr, b_ptr, out_ptr,
    Bsz, IC, OC, K, Wlen,
    stride, pad, dil, has_bias,
    BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)

    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    t_mask = (t >= 0) & (t < Wlen)
    c_mask = c < OC

    # acc[t, c]
    acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K):
        for i in range(0, IC):
            xv = tl.load(x_ptr + t * IC + (t + k * dil - pad) * 0 + i * Wlen + (t + k * dil - pad),
                         mask=t_mask & ((t + k * dil - pad) >= 0) & ((t + k * dil - pad) < Wlen),
                         other=0.0)  # [T]
            wv = tl.load(w_ptr + c * (IC * K) + i * K + k, mask=c_mask, other=0.0)  # [C]
            acc += xv[:, None] * wv[None, :]  # [T, C]

    if has_bias:
        bias = tl.load(b_ptr + c, mask=c_mask, other=0.0)
        acc += bias[None, :]

    optr = out_ptr + t[:, None] * (OC * Bsz) + c[None, :] * Bsz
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
        Bsz, IC, Wlen = x.shape
        OC, K, _ = self.weight.shape
        stride, pad, dil = self.stride, self.padding, self.dilation

        out_len = (Wlen + 2 * pad - dil * (K - 1) - 1) // stride + 1
        out = torch.empty(Bsz, OC, out_len, device=x.device, dtype=x.dtype)

        bias_t = self.bias if self.has_bias else torch.zeros(1, device=x.device, dtype=x.dtype)

        BLOCK_T = 32
        BLOCK_C = 16
        n_tiles = triton.cdiv(out_len, BLOCK_T)
        c_tiles = triton.cdiv(OC, BLOCK_C)
        _conv1d_k[(n_tiles, c_tiles)](
            x, self.weight, bias_t, out,
            Bsz, IC, OC, K, Wlen,
            stride, pad, dil, 1 if self.has_bias else 0,
            BLOCK_T=BLOCK_T, BLOCK_C=BLOCK_C,
        )
        return out
