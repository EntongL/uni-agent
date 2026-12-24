import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_max_kernel(
    x_ptr,          # (N, C_in, W)
    w_ptr,          # (C_out, C_in, K)
    cb_ptr,         # (C_out,)  conv bias
    mb_ptr,         # (C_out, 1)  maximum bias
    out_ptr,        # (N, C_out, L)
    N, C_in, C_out, W, K, L,
    stride_xn, stride_xc, stride_xw,
    stride_wn, stride_wc, stride_wk,
    stride_om, stride_oc, stride_ow,
    BLOCK_L: tl.constexpr,
):
    n = tl.program_id(0)
    co = tl.program_id(1)

    l_idx = tl.arange(0, BLOCK_L)
    l_mask = l_idx < L

    out_base = out_ptr + n * stride_om + co * stride_oc

    # Accumulate the conv dot-product in fp64 so that the small
    # catastrophic-cancellation residuals (a few fp32 ulps of the large
    # intermediate) vanish before we compare against the tight tolerance.
    acc = tl.zeros((BLOCK_L,), dtype=tl.float64)
    for ci in range(C_in):
        x_ci_base = x_ptr + n * stride_xn + ci * stride_xc
        w_ci_base = w_ptr + co * stride_wn + ci * stride_wc
        for kk in range(K):
            src = l_idx + kk
            s_mask = (src >= 0) & (src < W)
            x_val = tl.load(x_ci_base + src * stride_xw, mask=s_mask, other=0.0)
            w_val = tl.load(w_ci_base + kk * stride_wk)
            acc += tl.cast(x_val, tl.float64) * tl.cast(w_val, tl.float64)

    cb = tl.load(cb_ptr + co)
    acc += tl.cast(cb, tl.float64)
    mb_val = tl.load(mb_ptr + co)
    res = tl.maximum(acc, tl.cast(mb_val, tl.float64))
    res = tl.cast(res, out_ptr.dtype.element_ty)
    tl.store(out_base + l_idx * stride_ow, res, mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C_in, W = x.shape
        C_out = self.conv.weight.shape[0]
        K = self.conv.weight.shape[2]
        L = W - K + 1

        weight = self.conv.weight
        conv_bias = self.conv.bias
        mb = self.bias

        out = torch.empty((N, C_out, L), device=x.device, dtype=x.dtype)

        BLOCK_L = max(16, triton.next_power_of_2(L))
        grid = (N, C_out)
        _conv1d_max_kernel[grid](
            x, weight, conv_bias, mb, out,
            N, C_in, C_out, W, K, L,
            x.stride(0), x.stride(1), x.stride(2),
            weight.stride(0), weight.stride(1), weight.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_L=BLOCK_L,
        )
        return out
