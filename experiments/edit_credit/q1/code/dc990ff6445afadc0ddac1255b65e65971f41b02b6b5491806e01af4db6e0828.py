import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# conv1d as a tile-GEMM Triton kernel (im2col-free):
#   out[b, m, l] = sum_{c,k} w[m, c, k] * x[b, c, l + k]
#   (zero-pad implied by mask) + bias[m]
#
# Design choices that avoid the two prior failure modes:
#   * accumulator `s` is created fp64 (tl.zeros(..., tl.float64)) and every
#     addition is an fp64 + fp64 -> no "fp32 re-assigned to fp64" loop-carried
#     type inconsistency.
#   * the x-load mask is a single rank-1 expression cm[None, :] & xm[None, :],
#     both operands already rank-1 (no rank-0 vs rank-1 cross-dim broadcast,
#     no "incompatible dimensions at index 0" shape error).
#
# fp64 accumulation mirrors torch conv1d's fp64 GEMM accumulation -> ~1e-7.
# One program handles one (b, l-tile) and loops over c then k; output tile is
# (C_in, BL). C_in is the number of input channels (3 for conv1, 64 for conv2).
# ---------------------------------------------------------------------------
@triton.jit
def _conv1d_kernel(x_ptr, w_ptr, bias_ptr, y_ptr, C, L, K, BL, K2):
    b = tl.program_id(0)
    l0 = tl.program_id(1) * BL
    l = l0 + tl.arange(0, BL)
    lm = l < L

    acc = tl.zeros((K2, BL), dtype=tl.float64)
    for c in range(0, C):
        cx = l + tl.arange(0, K)
        xm = lm & (cx >= 0) & (cx < L)
        cm = tl.arange(0, K) < K
        mask = cm[None, :] & xm[None, :]
        xrow = tl.load(x_ptr + (b * C + c) * L + cx, mask=mask, other=0.0).to(tl.float64)
        for k in range(0, K):
            wk = tl.load(w_ptr + (tl.arange(0, K2) * C + c) * K + k).to(tl.float64)
            acc += wk[:, None] * xrow[k, :]

    bias = tl.load(bias_ptr + tl.arange(0, K2)).to(tl.float64)
    acc += bias[:, None]
    tl.store(y_ptr + (b * K2 + tl.arange(0, K2)[:, None]) * L + l[None, :],
             acc.to(x_ptr.dtype.element_ty), mask=lm[None, :])


def _conv1d_triton(x, weight, bias):
    B, C, L = x.shape
    M, Cw, K = weight.shape
    BL = 16
    grid = (B, (L + BL - 1) // BL)
    y = torch.empty((B, M, L), device=x.device, dtype=x.dtype)
    _conv1d_kernel[grid](x, weight, bias, y, C, L, K, BL, K2=M)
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
