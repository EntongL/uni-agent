import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_argmin_kernel(
    x_ptr, w_ptr, out_ptr,
    N, C_in, C_out, H, W,
    KH, KW,
    stride_h, stride_w,
    pad_h, pad_w,
    dilation_h, dilation_w,
    H_out, W_out,
    BLOCK_OW: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // H_out
    oh = pid % H_out

    in_h0 = oh * stride_h - pad_h

    for ow_start in range(0, W_out, BLOCK_OW):
        ow_idx = ow_start + tl.arange(0, BLOCK_OW)
        ow_mask = ow_idx < W_out

        in_w0 = ow_start * stride_w - pad_w

        best_val = tl.full([BLOCK_OW], float('inf'), dtype=tl.float32)
        best_idx = tl.zeros([BLOCK_OW], dtype=tl.int64)

        for oc in range(0, C_out):
            acc = tl.zeros([BLOCK_OW], dtype=tl.float32)
            for kh in range(0, KH):
                ih = in_h0 + kh * dilation_h
                ih_ok = (ih >= 0) & (ih < H)
                for kw in range(0, KW):
                    iw = in_w0 + tl.arange(0, BLOCK_OW) * stride_w + kw * dilation_w
                    iw_ok = (iw >= 0) & (iw < W) & ow_mask
                    for ic in range(0, C_in):
                        w_val = tl.load(w_ptr + (oc * C_in + ic) * KH * KW + kh * KW + kw)
                        x_val = tl.load(
                            x_ptr + (n * C_in + ic) * H * W + ih * W + iw,
                            mask=iw_ok & ih_ok,
                            other=0.0,
                        )
                        acc += x_val * w_val
            is_better = acc < best_val
            best_val = tl.where(is_better, acc, best_val)
            best_idx = tl.where(is_better, tl.full([BLOCK_OW], oc, dtype=tl.int64), best_idx)

        # out shape: (N, C_out, H_out, W_out), argmin over dim=1 with keepdim
        # result shape: (N, 1, H_out, W_out) -- but reference returns (N, C_out, H_out, W_out)
        # Actually torch.argmin(x, dim=1, keepdim=True) on (N, C_out, H_out, W_out)
        # returns (N, 1, H_out, W_out)
        # So out should be (N, 1, H_out, W_out)
        tl.store(
            out_ptr + n * H_out * W_out + oh * W_out + ow_idx,
            best_idx,
            mask=ow_mask,
        )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias,
        )

    def forward(self, x):
        N, C_in, H, W = x.shape
        kh = kw = self.kernel_size
        sh = sw = self.stride
        ph = pw = self.padding
        dh = dw = self.dilation
        C_out = self.out_channels
        H_out = (H - (kh - 1) * dh - 2 * ph) // sh + 1
        W_out = (W - (kw - 1) * dw - 2 * pw) // sw + 1
        # argmin with keepdim=True over dim=1 of (N, C_out, H_out, W_out) -> (N, 1, H_out, W_out)
        out = torch.empty((N, 1, H_out, W_out), dtype=torch.int64, device=x.device)
        w = self.conv.weight
        grid = (N * H_out,)
        _conv2d_argmin_kernel[grid](
            x, w, out,
            N, C_in, C_out, H, W,
            kh, kw, sh, sw, ph, pw, dh, dw,
            H_out, W_out,
            BLOCK_OW=64,
        )
        return out
