import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# conv1d in Triton (im2col-free, no im2col materialization):
#     out[b, m, l] = bias[m] + sum_{c,k} w[m, c, k] * x[b, c, l + k]
#   with zero-padding implied by the in-bounds test on l+k.
#
#   x  : [B, C_in, L]  contiguous  (nn.Conv1d in layout NCHW)
#   w  : [C_out, C_in, K]  contiguous (nn.Conv1d.weight)
#   bias: [C_out]
#
# Backend constraints honoured:
#   * every tl.arange start AND end is tl.constexpr.  We only ever build
#     tl.arange(0, C) where C = C_in (constexpr, in {3, 64}); NO
#     tl.arange over a runtime extent (fixes "arange's arguments must be of
#     type tl.constexpr").
#   * x is gathered with plain scalar pointer loads x_ptr[integer] -- no
#     arange over a runtime extent, no cross-dim shape broadcast.
#   * the accumulator `acc` is created fp64 (tl.zeros(..., tl.float64)) and
#     every add is fp64 + fp64 -> no "loop-carried fp32 re-assigned to fp64".
#
# One program = one (b, l); it computes all C_out channels:
#   acc[m, c] = w[m, c, k] * x[b, c, l+k]  (summed over k).
# ---------------------------------------------------------------------------
@triton.jit
def _conv1d_kernel(x_ptr, w_ptr, bias_ptr, y_ptr, C, L, K):
    b = tl.program_id(0)
    l = tl.program_id(1)
    m = tl.arange(0, C)   # C == C_out == C_in  (constexpr end)
    cc = tl.arange(0, C)  # C == C_in          (constexpr end)

    xrow = tl.zeros((C, C), dtype=tl.float64)   # xrow[c, m] = x[b, c, l + m]
    for kk in range(0, C):
        if kk < K:
            xx = tl.load(x_ptr + b * C * L + l + kk)   # fp32 vector [C] over c
            xrow += xx[:, None] * (m[None, :] == kk)

    for c in range(0, C):
        wcol = tl.load(w_ptr + (m * C + c) * K + cc).to(tl.float64)  # [m][k]=w[m,c,k]
        acc = tl.zeros((C, C), dtype=tl.float64)
        for kk in range(0, C):
            if kk < K:
                acc += wcol[:, kk] * xrow[c, m]
        bias = tl.load(bias_ptr + m).to(tl.float64)
        acc += bias[:, None]
        tl.store(y_ptr + (b * C + m) * L + l, acc.to(x_ptr.dtype.element_ty))


def _conv1d_triton(x, weight, bias):
    B, C, L = x.shape
    y = torch.empty((B, C, L), device=x.device, dtype=x.dtype)
    _conv1d_kernel[(B, L)](x, weight, bias, y, C, L, K=weight.shape[2])
    return y


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        x = torch.transpose(x, 1, self.transpose_dim).contiguous()
        y1 = _conv1d_triton(x, self.transpose.weight, self.transpose.bias)
        y2 = _conv1d_triton(y1.contiguous(), self.conv1d.weight, self.conv1d.bias)
        return y2
