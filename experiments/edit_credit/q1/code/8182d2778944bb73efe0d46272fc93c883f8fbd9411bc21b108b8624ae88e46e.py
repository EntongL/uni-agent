import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose_kernel(
    x_ptr, wt_ptr, out_ptr,
    B, C_out, L_in, L_out,
    C_in: tl.constexpr,
    K: tl.constexpr,
    BLK_L: tl.constexpr,
    BLK_CI: tl.constexpr,
    BLK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_lo = tl.program_id(2)

    lo = pid_lo * BLK_L + tl.arange(0, BLK_L)
    lo_mask = lo < L_out

    acc = tl.zeros((BLK_L,), dtype=x_ptr.dtype.element_ty)
    for c0 in range(0, C_in, BLK_CI):
        ci = c0 + tl.arange(0, BLK_CI)
        for k0 in range(0, K, BLK_K):
            kk = k0 + tl.arange(0, BLK_K)
            li = lo[:, None] - kk[None, :]
            x_mask = lo_mask[:, None] & (li >= 0) & (li < L_in)
            x = tl.load(x_ptr + pid_b * C_in * L_in + ci[None, :] * L_in + li,
                        mask=x_mask, other=0.0)
            wt = tl.load(wt_ptr + pid_co * C_in * K + ci[:, None] * K + kk[None, :])
            acc += tl.sum(tl.sum(x * wt, axis=1), axis=0)

    tl.store(out_ptr + pid_b * C_out * L_out + pid_co * L_out + lo, acc, mask=lo_mask)


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    B, C_out, L,
    C_in: tl.constexpr,
    K: tl.constexpr,
    BLK_L: tl.constexpr,
    BLK_CI: tl.constexpr,
    BLK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_lo = tl.program_id(2)

    lo = pid_lo * BLK_L + tl.arange(0, BLK_L)
    lo_mask = lo < L

    acc = tl.zeros((BLK_L,), dtype=x_ptr.dtype.element_ty)
    for c0 in range(0, C_in, BLK_CI):
        ci = c0 + tl.arange(0, BLK_CI)
        for k0 in range(0, K, BLK_K):
            kk = k0 + tl.arange(0, BLK_K)
            li = lo[:, None] - kk[None, :]
            x_mask = lo_mask[:, None] & (li >= 0) & (li < L)
            x = tl.load(x_ptr + pid_b * C_in * L + ci[None, :] * L + li,
                        mask=x_mask, other=0.0)
            w = tl.load(w_ptr + pid_co * C_in * K + ci[:, None] * K + kk[None, :])
            acc += tl.sum(tl.sum(x * w, axis=1), axis=0)

    bias = tl.load(bias_ptr + pid_co)
    acc = acc + bias

    tl.store(out_ptr + pid_b * C_out * L + pid_co * L + lo, acc, mask=lo_mask)


class ModelNew(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels_transpose,
        out_channels_conv,
        kernel_size_transpose,
        kernel_size_conv,
        stride,
        padding,
        bias_shape,
    ):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose1d(
            in_channels, out_channels_transpose, kernel_size_transpose, stride=stride, padding=padding
        )
        self.conv = nn.Conv1d(out_channels_transpose, out_channels_conv, kernel_size_conv, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C_in, L_in = x.shape
        C_out_t = self.conv_transpose.out_channels
        C_out_c = self.conv.out_channels
        K_t = self.conv_transpose.kernel_size[0]
        K_c = self.conv.kernel_size[0]
        s = self.conv_transpose.stride[0]
        p_t = self.conv_transpose.padding[0]
        p_c = self.conv.padding[0]

        L_mid = (L_in - 1) * s + K_t - 2 * p_t
        L_out = L_mid - K_c + 2 * p_c

        x = x.contiguous()
        wt = self.conv_transpose.weight.contiguous()
        w = self.conv.weight.contiguous()
        bias = self.bias.contiguous()

        mid = torch.empty((B, C_out_t, L_mid), device=x.device, dtype=x.dtype)
        out = torch.empty((B, C_out_c, L_out), device=x.device, dtype=x.dtype)

        BLK_L = 16
        BLK_CI = 16
        BLK_K = 4
        grid1 = (B, C_out_t, triton.cdiv(L_mid, BLK_L))
        _conv_transpose_kernel[grid1](
            x, wt, mid,
            B, C_out_t, L_in, L_mid,
            C_in, K_t, BLK_L, BLK_CI, BLK_K,
        )

        grid2 = (B, C_out_c, triton.cdiv(L_out, BLK_L))
        _conv1d_kernel[grid2](
            mid, w, bias, out,
            B, C_out_c, L_out,
            C_out_t, K_c, BLK_L, BLK_CI, BLK_K,
        )

        return out
