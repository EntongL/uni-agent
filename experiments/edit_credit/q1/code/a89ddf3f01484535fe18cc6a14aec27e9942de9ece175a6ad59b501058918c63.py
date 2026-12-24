import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_maximum_kernel(
    x_ptr, w_ptr, cb_ptr, bias_ptr, out_ptr,
    L, M,
    stride_bn, stride_bc, stride_bl,
    stride_wm, stride_wk, stride_wc,
    BLOCK_L: tl.constexpr,
    Cc: tl.constexpr,
    Kk: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_l = tl.arange(0, BLOCK_L)          # (BL,)
    offs_c = tl.arange(0, Cc)               # (C,)
    offs_k = tl.arange(0, Kk)               # (K,)
    l_mask = offs_l < L

    # weight tile (C, K): weight[m, c, k] with m fixed to pid_m
    w_base = w_ptr + pid_m * stride_wm
    w = tl.load(w_base + offs_c[:, None] * stride_wc
                + offs_k[None, :] * stride_wk)                       # (C, K)

    # x row tile (C, BL): x[n, c, l] with n fixed to pid_n
    x_base = x_ptr + pid_n * stride_bn
    x = tl.load(x_base + offs_c[:, None] * stride_bc
                + offs_l[None, :] * stride_bl,
                mask=l_mask[None, :], other=0.0)                      # (C, BL)

    acc = tl.zeros((BLOCK_L,), dtype=x.dtype)
    for k in tl.static_range(Kk):
        w_col = tl.sum(tl.where(offs_k[None, :] == k, w, 0.0), axis=1)  # (C,)
        # src index for tap k: l - (K-1-k), clamped to [0, BL) to avoid OOB reads
        src_idx = offs_l - (Kk - 1 - k)
        src_idx = tl.where(src_idx < 0, 0, src_idx)
        src_idx = tl.where(src_idx >= L, L - 1, src_idx)
        src_valid = (src_idx >= 0) & (src_idx < L) & l_mask
        xt = tl.load(x_base + offs_c[:, None] * stride_bc
                     + src_idx[None, :] * stride_bl,
                     mask=src_valid[None, :], other=0.0)               # (C, BL)
        acc += tl.sum(xt * w_col[:, None], axis=0)                    # (BL,)

    cb = tl.load(cb_ptr + pid_m)
    bias = tl.load(bias_ptr + pid_m)

    res = acc + cb
    res = tl.maximum(res, bias)

    tl.store(out_ptr + pid_n * M * L + pid_m * L + offs_l, res, mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size

    def forward(self, x):
        N, C, L = x.shape
        M = self._out_channels
        K = self._kernel_size

        w = self.conv.weight
        cb = self.conv.bias
        bias = self.bias

        out = torch.empty((N, M, L), device=x.device, dtype=x.dtype)

        BLOCK_L = 256
        grid = (N, M)

        _conv1d_maximum_kernel[grid](
            x, w, cb, bias, out,
            L, M,
            x.stride(0), x.stride(1), x.stride(2),
            w.stride(0), w.stride(1), w.stride(2),
            BLOCK_L=BLOCK_L,
            Cc=C, Kk=K,
        )
        return out


# Module-level shape helpers mirroring the reference episode.
batch_size = 128
in_channels = 3
out_channels = 16
width = 256
kernel_size = 3
bias_shape = (out_channels, 1)


def get_inputs():
    return [torch.randn(batch_size, in_channels, width)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape]
