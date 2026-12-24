import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_max_kernel(
    x_ptr,          # (N, C_in, W)
    w_ptr,          # (C_out, C_in, K)
    cb_ptr,         # (C_out,)  conv bias
    mb_ptr,         # (C_out, 1)  maximum bias
    out_ptr,        # (N, C_out, W)
    N, C_in, C_out, W, K,
    stride_xn, stride_xc, stride_xw,
    stride_wn, stride_wc, stride_wk,
    stride_om, stride_oc, stride_ow,
    BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    co = tl.program_id(1)

    w_idx = tl.arange(0, BLOCK_W)
    w_mask = w_idx < W

    # base pointer for this batch/channel output
    out_base = out_ptr + n * stride_om + co * stride_oc
    # conv bias for this output channel
    cb = tl.load(cb_ptr + co)

    acc = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty)
    for ci in range(C_in):
        for kk in range(K):
            src = w_idx + kk
            s_mask = (src >= 0) & (src < W)
            x_val = tl.load(
                x_ptr + n * stride_xn + ci * stride_xc + src * stride_xw,
                mask=s_mask, other=0.0,
            )
            w_val = tl.load(w_ptr + co * stride_wn + ci * stride_wc + kk * stride_wk)
            acc += x_val * w_val

    acc += cb
    mb_val = tl.load(mb_ptr + co)
    res = tl.maximum(acc, mb_val)
    tl.store(out_base + w_idx * stride_ow, res, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C_in, W = x.shape
        C_out = self.conv.weight.shape[0]
        K = self.conv.weight.shape[2]

        weight = self.conv.weight
        conv_bias = self.conv.bias
        mb = self.bias

        out = torch.empty((N, C_out, W), device=x.device, dtype=x.dtype)

        BLOCK_W = 256
        grid = (N, C_out)
        _conv1d_max_kernel[grid](
            x, weight, conv_bias, mb, out,
            N, C_in, C_out, W, K,
            x.stride(0), x.stride(1), x.stride(2),
            weight.stride(0), weight.stride(1), weight.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_W=BLOCK_W,
        )
        return out
