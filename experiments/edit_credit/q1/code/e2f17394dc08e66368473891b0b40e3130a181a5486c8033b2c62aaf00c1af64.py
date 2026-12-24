import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_maximum_kernel(
    x_ptr, w_ptr, cb_ptr, bias_ptr, out_ptr,
    L, M, C,
    stride_bn, stride_bc, stride_bl,
    stride_wm, stride_wc, stride_wk,
    out_bn, out_bm, out_bl,
    BLOCK_L: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
    K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_l = tl.arange(0, BLOCK_L)          # (BL,)
    offs_c = tl.arange(0, BLOCK_C)          # (BC,) power-of-two >= C
    offs_k = tl.arange(0, BLOCK_K)          # (BK,) power-of-two >= K
    l_mask = offs_l < L                     # (BL,)
    c_mask = offs_c < C                     # (BC,)
    k_mask = offs_k < K                     # (BK,)

    x_base = x_ptr + pid_n * stride_bn
    w_base = w_ptr + pid_m * stride_wm

    # Weight tile (C, K) for this output channel: weight[m, c, k].
    w = tl.load(w_base + offs_c[:, None] * stride_wc
                + offs_k[None, :] * stride_wk,
                mask=c_mask[:, None] & k_mask[None, :], other=0.0)   # (BC, BK)

    acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
    for k in tl.static_range(K):
        w_col = tl.sum(tl.where(offs_k[None, :] == k, w, 0.0), axis=1)  # (BC,)
        # src index for tap k: l - (K-1-k), clamped into [0, L).
        src_idx = offs_l - (K - 1 - k)
        src_idx = tl.maximum(src_idx, 0)
        src_idx = tl.minimum(src_idx, L - 1)
        src_valid = (src_idx >= 0) & (src_idx < L) & l_mask
        xt = tl.load(x_base + offs_c[:, None] * stride_bc
                     + src_idx[None, :] * stride_bl,
                     mask=c_mask[:, None] & src_valid[None, :], other=0.0)
        acc += tl.sum(xt * w_col[:, None], axis=0)                    # (BL,)

    cb = tl.load(cb_ptr + pid_m)
    bias = tl.load(bias_ptr + pid_m)

    res = acc + cb
    res = tl.maximum(res, bias)

    # Implicit fp32 -> output element-type conversion on store (no explicit
    # torch.dtype is passed into the kernel, which this Triton version rejects).
    tl.store(out_ptr + pid_n * out_bn + pid_m * out_bm + offs_l * out_bl,
             res, mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size
        self._block = 256

    def forward(self, x):
        N, C, L = x.shape
        M = self._out_channels
        K = self._kernel_size
        BL = self._block
        BC = max(16, triton.next_power_of_2(C))
        BK = max(16, triton.next_power_of_2(K))

        w = self.conv.weight
        cb = self.conv.bias
        bias = self.bias

        sx_n, sx_c, sx_l = x.stride(0), x.stride(1), x.stride(2)

        # Contiguous (N, M, L) output matching the reference output layout.
        out = torch.empty((N, M, L), device=x.device, dtype=x.dtype)
        out_bn, out_bm, out_bl = out.stride(0), out.stride(1), out.stride(2)

        grid = (N, M)
        _conv1d_maximum_kernel[grid](
            x, w, cb, bias, out,
            L, M, C,
            sx_n, sx_c, sx_l,
            w.stride(0), w.stride(1), w.stride(2),
            out_bn, out_bm, out_bl,
            BLOCK_L=BL,
            BLOCK_C=BC,
            BLOCK_K=BK,
            K=K,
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
