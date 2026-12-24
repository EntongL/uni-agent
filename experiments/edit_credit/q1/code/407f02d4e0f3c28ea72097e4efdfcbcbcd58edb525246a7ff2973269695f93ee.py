import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    B, C, L,
    K, OC, Kk,
    Wstride, P, D,
    BLK_L: tl.constexpr, BLK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_k = tl.program_id(2)

    oc0 = pid_k * K
    base_n = pid_n * OC + oc0

    c = tl.arange(0, BLK_K)
    kmask = c < Kk
    w = tl.load(w_ptr + oc0 * C * Kk + c[None, :] * C, mask=kmask[None, :], other=0.0)

    l0 = tl.program_id(3) * BLK_L
    l = l0 + tl.arange(0, BLK_L)
    lmask = l < L
    lmask2d = lmask[:, None] & kmask[None, :]

    xs = tl.load(x_ptr + pid_b * C * L + c[None, :] * L + l[:, None], mask=lmask2d, other=0.0)
    y = tl.sum(w * xs, 1)
    bias = tl.load(b_ptr + base_n)
    y = y + bias

    tl.store(y_ptr + base_n * L + l, y, mask=lmask)


def _conv1d(x, w, b, Kk, P, D):
    B, C, L = x.shape
    OC = w.shape[0]
    Lout = (L + 2 * P - Kk) // D + 1
    y = torch.empty((B, OC, Lout), dtype=x.dtype, device=x.device)
    BLK_L = 32
    BLK_K = triton.next_power_of_2(max(C, 1))
    grid = (OC, B, 1, triton.cdiv(Lout, BLK_L))
    _conv1d_kernel[grid](x, w, b, y, B, C, L, Kk, OC, Kk, w.stride(0), P, D,
                         BLK_L=BLK_L, BLK_K=BLK_K)
    return y


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        x = torch.transpose(x, 1, self.transpose_dim)
        x = _conv1d(x, self.transpose.weight, self.transpose.bias,
                    self.transpose.kernel_size[0], self.transpose.padding[0], self.transpose.stride[0])
        x = _conv1d(x, self.conv1d.weight, self.conv1d.bias,
                    self.conv1d.kernel_size[0], self.conv1d.padding[0], self.conv1d.stride[0])
        return x
